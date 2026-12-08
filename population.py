"""Synthetic population with correlated attributes (postcode, age, student, income, children)."""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def _postcodes(rng: np.random.Generator, n: int) -> np.ndarray:
    """Draw postcodes with Zipf-like sizes, so a few postcodes are large and some are tiny."""
    ranks = np.arange(1, config.N_POSTCODES + 1)
    weights = ranks ** -config.ZIPF_EXPONENT
    names = np.array([f"{75000 + 10 * r:05d}" for r in ranks])
    return rng.choice(names, size=n, p=weights / weights.sum())


def _ages(rng: np.random.Generator, n: int) -> np.ndarray:
    """Ages 18-75, mostly 25-50: a truncated normal mixed with a uniform tail."""
    ages = rng.normal(37, 11, size=n)
    bad = (ages < 18) | (ages > 75)
    while bad.any():  # resample out-of-range values (truncation without piling up at the bounds)
        ages[bad] = rng.normal(37, 11, size=bad.sum())
        bad = (ages < 18) | (ages > 75)
    uniform = rng.random(n) < 0.15
    ages[uniform] = rng.uniform(18, 76, size=uniform.sum())
    return np.floor(ages).astype(int)


def _students(rng: np.random.Generator, age: np.ndarray) -> np.ndarray:
    """Student status: likely under 25, rare above 30."""
    p = np.select([age < 25, age <= 30], [0.6, 0.15], default=0.02)
    return rng.random(len(age)) < p


def _incomes(rng: np.random.Generator, age: np.ndarray, student: np.ndarray) -> np.ndarray:
    """Log-normal yearly income in euros, peaking at ages 40-55, lower for students and the young."""
    median = np.interp(age, [18, 25, 40, 55, 65, 75], [14_000, 26_000, 45_000, 46_000, 38_000, 30_000])
    median = np.where(student, median * 0.4, median)
    income = rng.lognormal(np.log(median), 0.45)
    return np.clip(np.round(income / 1000) * 1000, 0, 150_000).astype(int)


def _children(rng: np.random.Generator, age: np.ndarray, student: np.ndarray) -> np.ndarray:
    """Number of children 0-4: P(>=1) grows with age, low for students."""
    p_any = 0.8 / (1 + np.exp(-(age - 32) / 4))
    p_any = np.where(student, p_any * 0.2, p_any)
    has_any = rng.random(len(age)) < p_any
    count = rng.choice([1, 2, 3, 4], size=len(age), p=[0.4, 0.4, 0.15, 0.05])
    return np.where(has_any, count, 0)


def make_population(n: int = config.N_PEOPLE, seed: int = config.SEED) -> pd.DataFrame:
    """Return a DataFrame with one row per person: pid, postcode, age, student, income, children."""
    rng = np.random.default_rng(seed)
    postcode = _postcodes(rng, n)
    age = _ages(rng, n)
    student = _students(rng, age)
    return pd.DataFrame({
        "pid": np.arange(n),
        "postcode": postcode,
        "age": age,
        "student": student,
        "income": _incomes(rng, age, student),
        "children": _children(rng, age, student),
    })


def summarize(pop: pd.DataFrame) -> str:
    """Short text summary of postcode sizes and attribute ranges."""
    sizes = pop["postcode"].value_counts()
    lines = [
        f"{len(pop)} people, {len(sizes)} postcodes",
        f"postcode sizes (largest to smallest): {sizes.tolist()}",
        f"small postcodes (<= {config.SMALL_POSTCODE_SHARE:.0%} of people): "
        f"{(small := sizes[sizes <= config.SMALL_POSTCODE_SHARE * len(pop)]).size} ({small.sum()} people)",
        f"age: {pop.age.min()}-{pop.age.max()}, median {pop.age.median():.0f}, "
        f"share 25-50: {pop.age.between(25, 50).mean():.0%}",
        f"student: {pop.student.mean():.1%} overall, {pop[pop.age < 25].student.mean():.0%} under 25",
        f"income: {pop.income.min():,}-{pop.income.max():,} EUR, median {pop.income.median():,.0f}",
        f"children: {pop.children.value_counts().sort_index().to_dict()}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(summarize(make_population()))
