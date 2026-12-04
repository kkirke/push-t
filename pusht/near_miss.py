"""Why does the diffusion policy get close but not succeed?

    python -m pusht.near_miss outputs/diffusion/eval_*.json [--videos 3]

Reads evaluation files written by `pusht.diffusion_policy eval` and reports:
- outcome buckets: success (coverage > 0.95), near miss (peak coverage >= 0.85),
  partial, and far;
- how much coverage is lost after the peak ("regression": peak minus final);
- when in the episode the peak happens;
- plots of the peak-coverage histogram and the coverage traces of near misses;
- optionally, videos of near-miss episodes replayed from their recorded actions.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from pusht.common import OUTPUTS, make_env, save_video

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = OUTPUTS / "near_miss"
SUCCESS, NEAR = 0.95, 0.85


def bucket(ep):
    peak = max(ep["coverage"])
    if ep["success"]:
        return "success"
    if peak >= NEAR:
        return "near miss"
    return "partial" if peak >= 0.5 else "far"


def analyse(episodes):
    peaks = np.array([max(e["coverage"]) for e in episodes])
    finals = np.array([e["coverage"][-1] for e in episodes])
    peak_step = np.array([int(np.argmax(e["coverage"])) for e in episodes])
    steps = np.array([e["steps"] for e in episodes])
    kinds = [bucket(e) for e in episodes]
    fail = np.array([k != "success" for k in kinds])
    row = {k: kinds.count(k) for k in ("success", "near miss", "partial", "far")}
    row.update({
        "episodes": len(episodes),
        "median_peak_coverage": float(np.median(peaks)),
        "failures_peak_in_0.90-0.95": int(((peaks >= 0.90) & fail).sum()),
        "mean_regression_after_peak(failures)": float((peaks - finals)[fail].mean()) if fail.any() else 0.0,
        "failures_losing_>0.2_after_peak": int(((peaks - finals) > 0.2)[fail].sum()),
        "median_peak_step(failures)": float(np.median(peak_step[fail])) if fail.any() else None,
        "median_steps(successes)": float(np.median(steps[~fail])) if (~fail).any() else None,
    })
    return row


def plots(name, episodes, out):
    peaks = np.array([max(e["coverage"]) for e in episodes])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(peaks, bins=np.linspace(0, 1, 21), color="tab:blue", edgecolor="white")
    ax[0].axvline(SUCCESS, color="tab:red", ls="--", label="success threshold 0.95")
    ax[0].set(xlabel="peak coverage in episode", ylabel="episodes", title=f"{name}: peak coverage")
    ax[0].legend()
    for e in episodes:
        if bucket(e) == "near miss":
            ax[1].plot(e["coverage"], alpha=0.6)
    ax[1].axhline(SUCCESS, color="tab:red", ls="--")
    ax[1].set(xlabel="step", ylabel="coverage", ylim=(0, 1), title="near-miss episodes: coverage over time")
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=120)
    plt.close(fig)


def replay(ep, path):
    """Re-run the recorded actions on the same seed with rendering on."""
    env = make_env(render=True)
    env.reset(seed=ep["seed"])
    frames = [env.render()]
    for a in ep["action"]:
        _, _, term, trunc, _ = env.step(np.asarray(a, dtype=np.float32))
        frames.append(env.render())
        if term or trunc:
            break
    env.close()
    save_video(frames, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("evals", nargs="+")
    p.add_argument("--videos", type=int, default=0, help="near-miss videos per eval file")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    table = {}
    for f in args.evals:
        data = json.loads(Path(f).read_text())
        name = Path(f).stem.removeprefix("eval_")
        eps = data["episodes"]
        table[name] = analyse(eps) | {"success_rate": data["summary"]["success_rate"],
                                      "mean_max_reward": data["summary"]["mean_max_reward"]}
        plots(name, eps, OUT)
        near = sorted((e for e in eps if bucket(e) == "near miss"), key=lambda e: -max(e["coverage"]))
        for e in near[:args.videos]:
            replay(e, OUT / f"{name}_seed{e['seed']}.mp4")
    (OUT / "summary.json").write_text(json.dumps(table, indent=2))
    keys = list(next(iter(table.values())).keys())
    print("| metric | " + " | ".join(table) + " |")
    print("|---|" + "---:|" * len(table))
    for k in keys:
        cells = [f"{v[k]:.3f}" if isinstance(v[k], float) else str(v[k]) for v in table.values()]
        print(f"| {k} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
