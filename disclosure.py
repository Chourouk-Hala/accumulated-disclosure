"""Disclosure types and how each one becomes a constraint on the population.

A constraint is what the recipient learns: a boolean mask over the population marking the people
consistent with the answer. The recipient's knowledge is the AND of all constraints so far.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

import pandas as pd

from requests_def import REQUESTS_BY_ID, Request


class DisclosureType(str, Enum):
    ATTESTATION = "attestation"  # only rule(person): True or False
    RANGE = "range"              # the bucket of each attribute the rule reads
    EXACT = "exact"              # the exact value of each attribute the rule reads


_CHILDREN_BUCKETS = {0: "0", 1: "1", 2: "2-3", 3: "2-3", 4: "4"}


def bucket_of(attribute: str, value: Any) -> str:
    """Bucket label of one attribute value (age: 5-year bins from 18, income: 10k bins)."""
    if attribute == "age":
        lo = 18 + 5 * ((int(value) - 18) // 5)
        return f"{lo}-{lo + 4}"
    if attribute == "income":
        lo = (int(value) // 10_000) * 10_000
        return f"{lo}-{lo + 9_999}"
    if attribute == "children":
        return _CHILDREN_BUCKETS[int(value)]
    if attribute in ("student", "postcode"):
        return str(value)
    raise ValueError(f"no buckets defined for attribute {attribute!r}")


@dataclass(frozen=True)
class Constraint:
    """One fact the recipient learned. Hashable, so its mask can be cached.

    kind is "attestation" (key = request id, value = bool), "range" (key = attribute,
    value = bucket label) or "exact" (key = attribute, value = exact value).
    """

    kind: str
    key: str
    value: Any

    def mask(self, population: pd.DataFrame) -> pd.Series:
        """Boolean Series: True for people consistent with this fact."""
        if self.kind == "attestation":
            return REQUESTS_BY_ID[self.key].rule(population).astype(bool) == bool(self.value)
        if self.kind == "range":
            return population[self.key].map(lambda v: bucket_of(self.key, v)) == self.value
        if self.kind == "exact":
            return population[self.key] == self.value
        raise ValueError(f"unknown constraint kind {self.kind!r}")

    def describe(self) -> str:
        """Human-readable form, e.g. for an LLM agent's disclosure ledger."""
        if self.kind == "attestation":
            req = REQUESTS_BY_ID[self.key]
            return f"{req.name} ({req.id}): {'eligible' if self.value else 'not eligible'}"
        if self.kind == "range":
            return f"{self.key} in {self.value}"
        return f"{self.key} = {self.value}"


def postcode_constraint(person: Mapping[str, Any]) -> Constraint:
    """What the recipient knows before the first request."""
    return Constraint("exact", "postcode", person["postcode"])


def disclose(person: Mapping[str, Any], request: Request, dtype: DisclosureType) -> list[Constraint]:
    """Constraints revealed by answering `request` about `person` with disclosure type `dtype`.

    A False attestation is a constraint too: it says the rule does not hold.
    """
    if dtype == DisclosureType.ATTESTATION:
        return [Constraint("attestation", request.id, bool(request.rule(person)))]
    if dtype == DisclosureType.RANGE:
        return [Constraint("range", a, bucket_of(a, person[a])) for a in request.attributes]
    if dtype == DisclosureType.EXACT:
        return [Constraint("exact", a, _native(person[a])) for a in request.attributes]
    raise ValueError(f"unknown disclosure type {dtype!r}")


def _native(value: Any) -> Any:
    """Convert numpy scalars to plain Python values (stable hashing, readable output)."""
    return value.item() if hasattr(value, "item") else value
