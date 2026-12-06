"""Comparing policies that were evaluated on the same starting states.

Every model is evaluated on the same simulator seeds, so two models can be compared
start by start (a paired comparison). Only the starts where exactly one of the two
succeeds carry information about the difference:

    only_a = starts solved by A but not B
    only_b = starts solved by B but not A
    difference in success rate = (only_a - only_b) / n

This is much tighter than comparing two independent 95% intervals, because the
many starts that both models solve (or both fail) cancel out.
"""

from math import comb, sqrt

import numpy as np
import pandas as pd


def paired_difference(a, b, z: float = 1.96) -> dict:
    """Success rate of A minus success rate of B on the same starts.

    Returns the counts of discordant starts, the difference with a Wald interval for
    paired proportions, and an exact two-sided McNemar (sign test) p-value."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    assert a.shape == b.shape and a.ndim == 1
    n = len(a)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    diff = (only_a - only_b) / n
    se = sqrt(max(only_a + only_b - (only_a - only_b) ** 2 / n, 0.0)) / n
    k, m = min(only_a, only_b), only_a + only_b
    p = min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    return {"n": n, "only_a": only_a, "only_b": only_b, "diff": diff,
            "ci_low": diff - z * se, "ci_high": diff + z * se, "p_mcnemar": p}


def paired_table(episodes: pd.DataFrame, reference: str, by: str = "model", seed_col: str = "train_seed") -> pd.DataFrame:
    """Reference minus each other model, per training seed and pooled over seeds.

    `episodes` has one row per (model, training seed, simulator seed) with a boolean
    `success` column."""
    wide = episodes.pivot_table(index=[seed_col, "seed"], columns=by, values="success", aggfunc="first")
    rows = []
    for other in [m for m in wide.columns if m != reference]:
        pair = wide[[reference, other]].dropna()
        for s, g in pair.groupby(level=0):
            rows.append({"model": other, seed_col: s, **paired_difference(g[reference], g[other])})
        rows.append({"model": other, seed_col: "pooled", **paired_difference(pair[reference], pair[other])})
    return pd.DataFrame(rows)


def seed_summary(rows: pd.DataFrame, by: str = "model", metric: str = "success_rate") -> pd.DataFrame:
    """Mean and standard deviation of a metric across training seeds."""
    g = rows.groupby(by, sort=False)[metric]
    return pd.DataFrame({"seeds": g.size(), "mean": g.mean(), "std": g.std(ddof=1),
                         "min": g.min(), "max": g.max()}).reset_index()
