"""Why does a policy get close but not succeed? Failure analysis from coverage traces.

Each episode is put in a bucket by the best goal coverage it ever reaches:

    success    coverage > 0.95 at some step (gym-pusht's success test)
    near miss  peak coverage 0.85-0.95: the T got almost into place
    partial    peak coverage 0.50-0.85
    far        peak coverage < 0.50

For failures we also measure how much coverage was lost after the peak, when
the peak happened, and whether the episode was still improving at the end
(i.e. it ran out of time rather than getting stuck).

`evaluate()` returns the per-step coverage traces this module needs; see
`scripts/run_experiments.py failures`.
"""

import numpy as np
import pandas as pd

SUCCESS, NEAR, PARTIAL = 0.95, 0.85, 0.50
BUCKETS = ["success", "near miss", "partial", "far"]
LATE_WINDOW = 30  # steps; "still improving" = best coverage of the last 30 steps beats everything before


def bucket(peak: float, success: bool) -> str:
    if success:
        return "success"
    if peak >= NEAR:
        return "near miss"
    return "partial" if peak >= PARTIAL else "far"


def episode_stats(coverage: np.ndarray, success: bool) -> dict:
    """Summary of one episode's coverage trace (one value per step)."""
    c = np.asarray(coverage, dtype=float)
    peak_step = int(np.argmax(c))
    late = len(c) > LATE_WINDOW and c[-LATE_WINDOW:].max() > c[:-LATE_WINDOW].max()
    return {
        "bucket": bucket(float(c.max()), bool(success)),
        "peak_coverage": float(c.max()),
        "peak_step": peak_step + 1,
        "final_coverage": float(c[-1]),
        "lost_after_peak": float(c.max() - c[-1]),
        "steps": len(c),
        "improving_at_end": bool(late and not success),
    }


def episode_table(result: dict) -> pd.DataFrame:
    """One row per episode from an `evaluate()` result."""
    rows = [{"seed": int(s), **episode_stats(c, ok)}
            for s, c, ok in zip(result["seeds"], result["coverage"], result["success"])]
    return pd.DataFrame(rows)


def summarize(episodes: pd.DataFrame) -> dict:
    fail = episodes[episodes.bucket != "success"]
    ok = episodes[episodes.bucket == "success"]
    row = {b: int((episodes.bucket == b).sum()) for b in BUCKETS}
    row.update({
        "episodes": len(episodes),
        "near_miss_share_of_failures": float((fail.bucket == "near miss").mean()) if len(fail) else float("nan"),
        "failures_improving_at_end": int(fail.improving_at_end.sum()),
        "failures_losing_over_0.2_after_peak": int((fail.lost_after_peak > 0.2).sum()),
        "median_peak_step_failures": float(fail.peak_step.median()) if len(fail) else float("nan"),
        "median_steps_successes": float(ok.steps.median()) if len(ok) else float("nan"),
    })
    return row
