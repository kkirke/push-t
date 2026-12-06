import numpy as np
import pandas as pd

from pusht_dp.stats import paired_difference, paired_table, seed_summary


def test_paired_difference_counts_only_discordant_starts():
    a = np.array([1, 1, 1, 0, 0, 1, 0, 1], bool)
    b = np.array([1, 0, 0, 0, 1, 1, 0, 1], bool)
    r = paired_difference(a, b)
    assert (r["only_a"], r["only_b"], r["n"]) == (2, 1, 8)
    assert np.isclose(r["diff"], a.mean() - b.mean())
    assert r["ci_low"] < r["diff"] < r["ci_high"]
    assert np.isclose(r["p_mcnemar"], 1.0)  # 2 vs 1 discordant is no evidence


def test_identical_models_have_zero_width_interval():
    a = np.array([1, 0, 1, 1], bool)
    r = paired_difference(a, a)
    assert r["diff"] == 0 and r["ci_low"] == r["ci_high"] == 0 and r["p_mcnemar"] == 1.0


def test_lopsided_discordance_is_significant():
    a = np.r_[np.ones(20, bool), np.zeros(180, bool)]
    b = np.zeros(200, bool)
    r = paired_difference(a, b)
    assert r["only_a"] == 20 and r["ci_low"] > 0 and r["p_mcnemar"] < 1e-5


def test_tables():
    rng = np.random.default_rng(0)
    eps = pd.DataFrame([{"model": m, "train_seed": s, "seed": i, "success": bool(rng.random() < p)}
                        for m, p in [("ref", 0.8), ("abl", 0.6)] for s in range(3) for i in range(50)])
    t = paired_table(eps, "ref")
    assert list(t.train_seed) == [0, 1, 2, "pooled"] and t.iloc[-1].n == 150
    rows = eps.groupby(["model", "train_seed"]).success.mean().rename("success_rate").reset_index()
    s = seed_summary(rows).set_index("model")
    assert s.loc["ref", "seeds"] == 3 and s.loc["ref", "mean"] > s.loc["abl", "mean"]
