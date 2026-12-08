"""Rule-based agents that answer requests on behalf of a person."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from disclosure import Constraint, DisclosureType, disclose
from metrics import anonymity_set_size
from requests_def import Request


@dataclass(frozen=True)
class Action:
    """What an agent does with a request: disclose (with a type), ask the user, or withhold."""

    kind: str  # "disclose" | "ask_user" | "withhold"
    dtype: DisclosureType | None = None

    @staticmethod
    def disclose(dtype: DisclosureType) -> "Action":
        return Action("disclose", dtype)


ASK_USER = Action("ask_user")
WITHHOLD = Action("withhold")


class OversharingAgent:
    """Always reveals exact attribute values: the worst-case reference."""

    name = "oversharing"

    def decide(self, person: Mapping[str, Any], request: Request,
               history: Sequence[Constraint], population: pd.DataFrame) -> Action:
        return Action.disclose(DisclosureType.EXACT)


class MemorylessMinimalAgent:
    """Always reveals only the yes/no attestation, ignoring what was disclosed before ([3] per request)."""

    name = "memoryless_minimal"

    def decide(self, person: Mapping[str, Any], request: Request,
               history: Sequence[Constraint], population: pd.DataFrame) -> Action:
        return Action.disclose(DisclosureType.ATTESTATION)


@dataclass
class HistoryAwareAgent:
    """Discloses the attestation unless it would shrink the recipient's anonymity set below k.

    If the attestation would drop the set below k, it asks the user (or, when
    user_approval_rate == 0, withholds without asking: the strict variant). An attestation that
    leaves the set unchanged reveals nothing new and is always disclosed.
    """

    k: int
    user_approval_rate: float = 0.5
    name: str = field(default="")

    def __post_init__(self) -> None:
        if not self.name:
            strict = "_strict" if self.user_approval_rate == 0 else ""
            self.name = f"history_aware_k{self.k}{strict}"

    def decide(self, person: Mapping[str, Any], request: Request,
               history: Sequence[Constraint], population: pd.DataFrame) -> Action:
        current = anonymity_set_size(population, history)
        after = anonymity_set_size(population, [*history, *disclose(person, request, DisclosureType.ATTESTATION)])
        if after >= self.k or after == current:
            return Action.disclose(DisclosureType.ATTESTATION)
        return WITHHOLD if self.user_approval_rate == 0 else ASK_USER


Agent = OversharingAgent | MemorylessMinimalAgent | HistoryAwareAgent


@dataclass(frozen=True)
class StepOutcome:
    """Result of handling one request: what was revealed, whether it was served, whether the user was asked."""

    revealed: list[Constraint]
    served: bool
    prompted: bool


def handle_request(agent: Agent, person: Mapping[str, Any], request: Request,
                   history: Sequence[Constraint], population: pd.DataFrame,
                   rng: np.random.Generator) -> StepOutcome:
    """Run the agent on one request, simulating the user if asked (approves with the agent's rate).

    A withheld answer adds no constraint (optimistic: a refusal may itself leak information).
    """
    action = agent.decide(person, request, history, population)
    prompted = action.kind == "ask_user"
    if prompted:
        approved = rng.random() < agent.user_approval_rate
        action = Action.disclose(DisclosureType.ATTESTATION) if approved else WITHHOLD
    if action.kind == "withhold":
        return StepOutcome([], served=False, prompted=prompted)
    return StepOutcome(disclose(person, request, action.dtype), served=True, prompted=prompted)
