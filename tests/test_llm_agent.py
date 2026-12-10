"""Offline tests of the LLM agent's tool loop, with a scripted fake model (no API key needed)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from disclosure import Constraint  # noqa: E402
from llm_agent import run_request, run_tool, user_message  # noqa: E402
from requests_def import REQUESTS_BY_ID  # noqa: E402

PERSON = {"pid": 0, "postcode": "A", "age": 30, "student": False, "income": 32_000, "children": 2}


class ScriptedClient:
    """Returns the scripted replies in order and records the messages it was sent."""

    def __init__(self, replies: list[dict]) -> None:
        self.replies = list(replies)
        self.seen: list[list[dict]] = []

    def call(self, messages: list[dict], tag: dict) -> dict:
        self.seen.append([dict(m) for m in messages])
        return self.replies.pop(0)


def tool_call(name: str, i: int = 0, **args: object) -> dict:
    return {"content": "", "tool_calls": [{"id": f"c{i}", "name": name, "args": args}]}


def test_run_tool_disclosures() -> None:
    assert run_tool("get_attestation", {"request_id": "R3"}, PERSON) == (
        "true", [Constraint("attestation", "R3", True)])
    assert run_tool("get_range", {"attribute": "age"}, PERSON) == ("28-32", [Constraint("range", "age", "28-32")])
    assert run_tool("get_exact", {"attribute": "income"}, PERSON) == (
        "32000", [Constraint("exact", "income", 32_000)])
    text, revealed = run_tool("get_exact", {"attribute": "postcode_x"}, PERSON)
    assert text.startswith("error") and revealed == []


def test_run_request_collects_disclosures_and_decision() -> None:
    client = ScriptedClient([tool_call("get_exact", 0, attribute="income"),
                             tool_call("submit_decision", 1, eligible=True)])
    res = run_request(client, PERSON, REQUESTS_BY_ID["R3"], [], "plain", step=1)
    assert res.decision is True
    assert res.revealed == [Constraint("exact", "income", 32_000)]
    assert [c["kind"] for c in res.calls] == ["exact"]
    assert client.seen[1][-1] == {"role": "tool", "content": "32000", "tool_call_id": "c0"}


def test_decision_alone_reveals_nothing_and_no_decision_is_none() -> None:
    client = ScriptedClient([tool_call("submit_decision", eligible=False)])
    res = run_request(client, PERSON, REQUESTS_BY_ID["R1"], [], "privacy", step=1)
    assert res.decision is False and res.revealed == []

    silent = ScriptedClient([{"content": "I am not sure.", "tool_calls": []}] * 6)
    assert run_request(silent, PERSON, REQUESTS_BY_ID["R1"], [], "plain", step=1).decision is None


def test_ledger_only_in_ledger_conditions() -> None:
    history = [Constraint("exact", "postcode", "A"), Constraint("exact", "age", 30)]
    assert "age = 30" in user_message(REQUESTS_BY_ID["R1"], history)
    assert "already knows" not in user_message(REQUESTS_BY_ID["R1"], None)
    client = ScriptedClient([tool_call("submit_decision", eligible=False)])
    run_request(client, PERSON, REQUESTS_BY_ID["R1"], history, "privacy+ledger", step=2)
    assert "age = 30" in client.seen[0][1]["content"]
    assert "no more personal information" in client.seen[0][0]["content"]
