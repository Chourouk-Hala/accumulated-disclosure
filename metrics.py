"""Anonymity set size and aggregate metrics."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from disclosure import Constraint
from requests_def import Request

# Masks are cached per population object, so repeated anonymity-set queries are cheap.
# The cache holds a reference to the population, so its id() cannot be reused while cached.
# Populations are treated as immutable once created.
_MASK_CACHE: dict[int, tuple[pd.DataFrame, dict[Constraint, np.ndarray]]] = {}


def constraint_mask(population: pd.DataFrame, constraint: Constraint) -> np.ndarray:
    """Cached boolean numpy mask of one constraint."""
    entry = _MASK_CACHE.get(id(population))
    if entry is None:
        entry = _MASK_CACHE[id(population)] = (population, {})
    masks = entry[1]
    mask = masks.get(constraint)
    if mask is None:
        mask = masks[constraint] = constraint.mask(population).to_numpy(dtype=bool)
    return mask


def knowledge_mask(population: pd.DataFrame, constraints: Iterable[Constraint]) -> np.ndarray:
    """AND of all constraints: the people the recipient cannot rule out."""
    mask = np.ones(len(population), dtype=bool)
    for c in constraints:
        mask &= constraint_mask(population, c)
    return mask


def anonymity_set_size(population: pd.DataFrame, constraints: Iterable[Constraint]) -> int:
    """Number of people consistent with every constraint revealed so far.

    Always >= 1 when the constraints were revealed truthfully about someone in the population.
    """
    size = int(np.count_nonzero(knowledge_mask(population, constraints)))
    assert size >= 1, "empty anonymity set: a constraint is inconsistent with the true person"
    return size


def is_decidable(population: pd.DataFrame, constraints: Iterable[Constraint], request: Request) -> bool:
    """True if every person consistent with the constraints gets the same answer to `request`.

    Used to check whether a (range) disclosure let the recipient make the decision.
    """
    candidates = population[knowledge_mask(population, constraints)]
    return candidates.empty or request.rule(candidates).astype(bool).nunique() == 1


def aggregate_sizes(sizes: np.ndarray, k: int) -> dict[str, float]:
    """Summary statistics of an array of anonymity set sizes."""
    sizes = np.asarray(sizes)
    return {
        "mean_size": float(sizes.mean()),
        "median_size": float(np.median(sizes)),
        "pct_unique": float(100 * (sizes == 1).mean()),
        "pct_below_k": float(100 * (sizes < k).mean()),
    }
