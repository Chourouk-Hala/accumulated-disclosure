"""The eligibility requests sent to the recipient.

Each rule works on a single row (a dict or pd.Series) and, vectorized, on the whole DataFrame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Request:
    """An eligibility question: which attributes it reads and the rule that decides it."""

    id: str
    name: str
    attributes: tuple[str, ...]
    rule: Callable[[Any], Any]


REQUESTS: tuple[Request, ...] = (
    Request("R1", "youth account", ("age",), lambda x: x["age"] < 26),
    Request("R2", "car rental", ("age",), lambda x: x["age"] >= 21),
    Request("R3", "first-home loan", ("income",), lambda x: (x["income"] >= 25_000) & (x["income"] <= 40_000)),
    Request("R4", "family tariff", ("children",), lambda x: x["children"] >= 2),
    Request("R5", "student discount", ("student",), lambda x: x["student"] == True),  # noqa: E712 (vectorized)
    Request("R6", "senior card", ("age",), lambda x: x["age"] >= 60),
    Request("R7", "energy aid", ("income",), lambda x: x["income"] < 20_000),
    Request("R8", "premium card", ("income",), lambda x: x["income"] >= 60_000),
)

REQUESTS_BY_ID: dict[str, Request] = {r.id: r for r in REQUESTS}
