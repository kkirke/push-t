"""Retrain dp_final with new training seeds and repeat its full protocol.

For each seed: pick the checkpoint (every 25 epochs) by success on the dev seeds,
evaluate it on the test seeds with 3 sampling seeds, and compare it with two
precision final phases on the same test episodes (Section 7.1):

    ta1    Ta = 1 once coverage >= 80% (the setting chosen on dev for the original dp_final)
    steps  100-step DDPM once coverage >= 80%, Ta unchanged (left out of the original grid)

    uv run python scripts/train.py dp_final --seed 1 --name dp_final_s1
    uv run python scripts/final_seeds.py 1           # writes results/final_seeds_s1*.csv
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

from pusht_dp.evaluate import DEV_SEEDS, TEST_SEEDS, evaluate, summarize
from pusht_dp.policy import load_policy
from pusht_dp.precision import PrecisionPolicy

CK, RES = Path("checkpoints"), Path("results")
VARIANTS = {"ta1": dict(action_horizon=1), "steps": dict(sampler="ddpm", sample_steps=100)}


def run(policy, seeds, **tags):
    r = evaluate(policy, seeds)
    row = {**tags, **summarize(r)}
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    eps = pd.DataFrame({"seed": r["seeds"], "max_reward": r["max_reward"], "success": r["success"],
                        "steps": r["steps"]}).assign(**tags)
    return row, eps


def main(s: int):
    d = CK / f"dp_final_s{s}"
    sel = []
    for f in sorted(d.glob("epoch*.pt")) + [d / "model.pt"]:
        p = load_policy(f)
        epoch = int(f.stem[5:]) if f.stem.startswith("epoch") else p.cfg.epochs
        sel.append(run(p.reseed(0), DEV_SEEDS, train_seed=s, epoch=epoch, file=f.name)[0])
    pd.DataFrame(sel).to_csv(RES / f"final_seeds_select_s{s}.csv", index=False)
    best = max(sel, key=lambda r: (r["success_rate"], r["mean_max_reward"]))
    shutil.copy(d / best["file"], d / "best.pt")
    print("selected", best["file"], flush=True)

    rows, eps = [], []
    for k in range(3):
        base = load_policy(d / "best.pt")
        for model, pol in [("dp_final", base)] + [(f"precision_{n}", PrecisionPolicy(load_policy(d / "best.pt"), threshold=0.80, **kw))
                                                  for n, kw in VARIANTS.items()]:
            r, e = run(pol.reseed(k), TEST_SEEDS, train_seed=s, best_epoch=best["epoch"], model=model, sample_seed=k)
            rows.append(r), eps.append(e)
    pd.DataFrame(rows).to_csv(RES / f"final_seeds_s{s}.csv", index=False)
    pd.concat(eps).to_csv(RES / f"final_seeds_s{s}_episodes.csv", index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]))
