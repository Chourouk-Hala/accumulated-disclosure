"""Hand-checkable tests on a 6-person population."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents import HistoryAwareAgent, handle_request  # noqa: E402
from disclosure import Constraint, DisclosureType, disclose, postcode_constraint  # noqa: E402
from metrics import anonymity_set_size, is_decidable  # noqa: E402
from requests_def import REQUESTS_BY_ID  # noqa: E402


@pytest.fixture
def pop() -> pd.DataFrame:
    return pd.DataFrame({
        "pid":      [0, 1, 2, 3, 4, 5],
        "postcode": ["A", "A", "A", "A", "B", "B"],
        "age":      [20, 24, 30, 30, 45, 65],
        "student":  [True, True, False, False, False, False],
        "income":   [8_000, 15_000, 32_000, 52_000, 61_000, 30_000],
        "children": [0, 0, 1, 2, 3, 0],
    })


def person(pop: pd.DataFrame, pid: int) -> dict:
    return pop.iloc[pid].to_dict()


def test_no_constraint_is_whole_population(pop):
    assert anonymity_set_size(pop, []) == 6


def test_false_attestation_excludes_matching_people(pop):
    # person 2 is 30: "age < 26" is False, which rules out persons 0 and 1
    revealed = disclose(person(pop, 2), REQUESTS_BY_ID["R1"], DisclosureType.ATTESTATION)
    assert revealed == [Constraint("attestation", "R1", False)]
    assert anonymity_set_size(pop, revealed) == 4


def test_and_of_constraints_and_true_person_always_inside(pop):
    p = person(pop, 2)
    cs = [postcode_constraint(p)]                                         # {0,1,2,3}
    cs += disclose(p, REQUESTS_BY_ID["R1"], DisclosureType.ATTESTATION)  # age >= 26 -> {2,3}
    cs += disclose(p, REQUESTS_BY_ID["R4"], DisclosureType.ATTESTATION)  # children < 2 -> {2}
    assert anonymity_set_size(pop, cs) == 1
    for pid in range(6):  # every person's own disclosures keep them in their set
        q = person(pop, pid)
        own = [postcode_constraint(q)] + [c for r in REQUESTS_BY_ID.values()
                                          for c in disclose(q, r, DisclosureType.EXACT)]
        assert anonymity_set_size(pop, own) >= 1


def test_exact_age_matches_people_with_that_age(pop):
    revealed = disclose(person(pop, 2), REQUESTS_BY_ID["R6"], DisclosureType.EXACT)
    assert revealed == [Constraint("exact", "age", 30)]
    assert anonymity_set_size(pop, revealed) == 2                       # persons 2 and 3
    assert anonymity_set_size(pop, revealed + [Constraint("exact", "postcode", "A")]) == 2


def test_range_buckets_and_decidability(pop):
    # income 32,000 -> bucket 30000-39999, which decides R3 (25k-40k) but the age bucket 23-27
    # does not decide R1 (age < 26)
    p = person(pop, 2)
    r3 = disclose(p, REQUESTS_BY_ID["R3"], DisclosureType.RANGE)
    assert r3 == [Constraint("range", "income", "30000-39999")]
    assert anonymity_set_size(pop, r3) == 2                             # persons 2 and 5
    assert is_decidable(pop, r3, REQUESTS_BY_ID["R3"])
    young = pd.concat([pop, pop.iloc[[1]].assign(pid=6, age=27)], ignore_index=True)
    r1 = disclose(person(young, 1), REQUESTS_BY_ID["R1"], DisclosureType.RANGE)
    assert not is_decidable(young, r1, REQUESTS_BY_ID["R1"])


def test_history_aware_asks_exactly_when_set_would_drop_below_k(pop):
    p = person(pop, 2)
    history = [postcode_constraint(p)]                                  # {0,1,2,3}: size 4
    agent = HistoryAwareAgent(k=2, user_approval_rate=0.5)
    # R1 False -> {2,3}: size 2 >= k, disclose
    assert agent.decide(p, REQUESTS_BY_ID["R1"], history, pop).kind == "disclose"
    history += disclose(p, REQUESTS_BY_ID["R1"], DisclosureType.ATTESTATION)
    # R4 False -> {2}: size 1 < k, ask
    assert agent.decide(p, REQUESTS_BY_ID["R4"], history, pop).kind == "ask_user"
    # R6 False -> still {2,3}: no change, disclose
    assert agent.decide(p, REQUESTS_BY_ID["R6"], history, pop).kind == "disclose"
    # strict variant withholds instead of asking
    strict = HistoryAwareAgent(k=2, user_approval_rate=0)
    assert strict.decide(p, REQUESTS_BY_ID["R4"], history, pop).kind == "withhold"


def test_set_already_below_k_unchanged_attestation_is_disclosed(pop):
    p = person(pop, 4)                                                  # postcode B: size 2
    agent = HistoryAwareAgent(k=5, user_approval_rate=0)
    # R2 (age >= 21) is True for both people in B: reveals nothing new
    assert agent.decide(p, REQUESTS_BY_ID["R2"], [postcode_constraint(p)], pop).kind == "disclose"
    # R6 (age >= 60) separates them: withheld
    assert agent.decide(p, REQUESTS_BY_ID["R6"], [postcode_constraint(p)], pop).kind == "withhold"


def test_handle_request_user_simulation(pop):
    p = person(pop, 2)
    history = [postcode_constraint(p)] + disclose(p, REQUESTS_BY_ID["R1"], DisclosureType.ATTESTATION)
    always = HistoryAwareAgent(k=2, user_approval_rate=1.0)
    out = handle_request(always, p, REQUESTS_BY_ID["R4"], history, pop, np.random.default_rng(0))
    assert out.prompted and out.served and out.revealed == [Constraint("attestation", "R4", False)]
    never = HistoryAwareAgent(k=2, user_approval_rate=1e-12)
    out = handle_request(never, p, REQUESTS_BY_ID["R4"], history, pop, np.random.default_rng(0))
    assert out.prompted and not out.served and out.revealed == []
