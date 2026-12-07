"""Evaluate trained checkpoints and write every table used by the notebook/report.

    uv run python scripts/run_experiments.py            # all experiments
    uv run python scripts/run_experiments.py main horizon

Protocol: every design decision (action horizon, sampler, steps, EMA,
training length, ablations) is made on DEV_SEEDS (200000-200049). The
final comparison uses the held-out TEST_SEEDS (100000-100099), which are
evaluated once per model. Outputs go to results/ as CSV.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pusht_dp.evaluate import DEV_SEEDS, TEST_SEEDS, RandomPolicy, evaluate, summarize
from pusht_dp.policy import load_policy

CK = Path("checkpoints")
RES = Path("results")
RES.mkdir(exist_ok=True)


def run(policy, seeds, **tags):
    t = time.time()
    r = evaluate(policy, seeds)
    row = {**tags, **summarize(r), "eval_time_s": time.time() - t}
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    episodes = pd.DataFrame({"seed": r["seeds"], "max_reward": r["max_reward"],
                             "success": r["success"], "steps": r["steps"]}).assign(**tags)
    return row, episodes


def save(name, rows, episodes=None):
    pd.DataFrame(rows).to_csv(RES / f"{name}.csv", index=False)
    if episodes:
        pd.concat(episodes).to_csv(RES / f"{name}_episodes.csv", index=False)


def exp_main():
    """Headline comparison on the held-out test seeds. Diffusion is stochastic,
    so it is evaluated with 3 sampling seeds."""
    rows, eps = [], []
    r, e = run(RandomPolicy(), TEST_SEEDS, model="random", sample_seed=0); rows.append(r); eps.append(e)
    for name in ["linear", "mlp_single", "mlp_chunk"]:
        r, e = run(load_policy(CK / name / "model.pt"), TEST_SEEDS, model=name, sample_seed=0)
        rows.append(r), eps.append(e)
    # "dp" = first run with paper defaults (500 epochs, Ta=8); "dp_final" = tuned.
    for name, f in [("dp", CK / "dp" / "model.pt"), ("dp_final", CK / "dp_final" / "best.pt")]:
        p = load_policy(f)
        for s in range(3):
            r, e = run(p.reseed(s), TEST_SEEDS, model=name, sample_seed=s)
            rows.append(r), eps.append(e)
    save("main", rows, eps)


def exp_select():
    """Pick the final checkpoint (every 25 epochs) on the dev seeds -> best.pt."""
    import shutil
    rows = []
    files = sorted((CK / "dp_final").glob("epoch*.pt")) + [CK / "dp_final" / "model.pt"]
    for f in files:
        p = load_policy(f)
        epoch = int(f.stem[5:]) if f.stem.startswith("epoch") else p.cfg.epochs
        rows.append(run(p.reseed(0), DEV_SEEDS, epoch=epoch, file=f.name)[0])
    save("final_selection", rows)
    best = max(rows, key=lambda r: (r["success_rate"], r["mean_max_reward"]))
    print("selected", best["file"])
    shutil.copy(CK / "dp_final" / best["file"], CK / "dp_final" / "best.pt")


def exp_horizon():
    """How many actions to execute before replanning (receding horizon)."""
    rows = []
    for name in ["dp", "mlp_chunk"]:
        p = load_policy(CK / name / "model.pt")
        for ta in [1, 2, 4, 8, 12, 15]:
            p.action_horizon = ta
            rows.append(run(p.reseed(0), DEV_SEEDS, model=name, action_horizon=ta)[0])
    save("horizon", rows)


def exp_sampler():
    """Number of denoising steps: quality vs. inference cost."""
    import torch
    p = load_policy(CK / "dp_final" / "best.pt")
    rows = []
    for sampler, steps in [("ddim", 2), ("ddim", 4), ("ddim", 8), ("ddim", 16), ("ddim", 32), ("ddim", 100), ("ddpm", 100)]:
        p.sampler, p.sample_steps = sampler, steps
        # Latency of one planning call for a single environment.
        import numpy as np
        x = np.random.default_rng(0).uniform(100, 400, (1, p.obs_horizon, 18)).astype("float32")
        p.predict(x)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(20):
            p.predict(x)
        torch.cuda.synchronize()
        ms = (time.time() - t) / 20 * 1000
        rows.append(run(p.reseed(0), DEV_SEEDS, sampler=sampler, steps=steps, latency_ms=ms)[0])
    save("sampler", rows)


def exp_ema():
    rows = []
    for which in ["model", "model_raw"]:
        p = load_policy(CK / "dp" / f"{which}.pt")
        rows.append(run(p.reseed(0), DEV_SEEDS, weights="EMA" if which == "model" else "raw")[0])
    save("ema", rows)


def exp_training_length():
    """Success vs. training epochs, from the intermediate EMA checkpoints."""
    rows = []
    for f in sorted((CK / "dp").glob("epoch*.pt")) + [CK / "dp" / "model.pt"]:
        epoch = int(f.stem[5:]) if f.stem.startswith("epoch") else load_policy(f).cfg.epochs
        rows.append(run(load_policy(f).reseed(0), DEV_SEEDS, epoch=epoch)[0])
    save("training_length", rows)


def exp_ablations():
    rows = []
    for name, desc in [("dp_250", "reference (250 epochs, Ta=4)"), ("dp_absolute", "absolute actions"),
                       ("dp_obs1", "1 obs frame"), ("dp_small", "small U-Net")]:
        f = CK / name / "model.pt"
        if not f.exists():
            print("skip", name)
            continue
        rows.append(run(load_policy(f).reseed(0), DEV_SEEDS, model=name, change=desc)[0])
    save("ablations", rows)


MULTISEED = [("dp_250", "reference (250 epochs, Ta=4)"), ("dp_obs1", "1 obs frame"),
             ("dp_small", "small U-Net"), ("dp_absolute", "absolute actions")]


def exp_multiseed():
    """Section 6.7 ablations with 3 training seeds each, evaluated on the same 200 dev
    starts so models can be compared start by start. Train first: scripts/multiseed.sh."""
    from pusht_dp.stats import paired_table, seed_summary
    rows, eps = [], []
    for name, desc in MULTISEED:
        for s in range(3):
            f = CK / f"{name}_s{s}" / "model.pt"
            if not f.exists():
                print("skip", f)
                continue
            r, e = run(load_policy(f).reseed(0), DEV_SEEDS, model=name, change=desc, train_seed=s)
            rows.append(r), eps.append(e)
    save("multiseed", rows, eps)
    summary = seed_summary(pd.DataFrame(rows))
    paired = paired_table(pd.concat(eps), reference="dp_250")
    summary.to_csv(RES / "multiseed_summary.csv", index=False)
    paired.to_csv(RES / "multiseed_paired.csv", index=False)
    print(summary.to_string(index=False)); print(paired.to_string(index=False))


def exp_sampling_noise():
    """Noise floor for the paired comparison: each reference model against itself with a
    different sampling seed, on the same dev starts. Needs multiseed_episodes.csv."""
    from pusht_dp.stats import paired_difference
    base = pd.read_csv(RES / "multiseed_episodes.csv")
    rows = []
    for s in range(3):
        f = CK / f"dp_250_s{s}" / "model.pt"
        r, e = run(load_policy(f).reseed(1), DEV_SEEDS, model="dp_250", train_seed=s, sample_seed=1)
        b = base[(base.model == "dp_250") & (base.train_seed == s)].set_index("seed").loc[e.seed]
        rows.append({"train_seed": s, "success_sample0": b.success.mean(), "success_sample1": r["success_rate"],
                     **paired_difference(b.success.values, e.success.values)})
    pd.DataFrame(rows).to_csv(RES / "sampling_noise.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


PRECISION_GRID = [  # settings used once coverage >= threshold; dp_final runs Ta=4, DDIM 16 otherwise
    dict(action_horizon=1),
    dict(action_horizon=2),
    dict(action_horizon=1, sampler="ddpm", sample_steps=100),
]


def _precision_policy(threshold, fine):
    from pusht_dp.precision import PrecisionPolicy
    return PrecisionPolicy(load_policy(CK / "dp_final" / "best.pt"), threshold=threshold, **fine)


def _precision_tags(p, threshold, fine):
    return dict(threshold=threshold, fine_ta=p.precise["action_horizon"], fine_sampler=p.precise["sampler"],
                fine_steps=p.precise["sample_steps"])


def exp_precision():
    """Precision final phase (dev seeds): switch planning settings once coverage
    passes a threshold. The first row is dp_final unchanged, for reference."""
    rows = [run(load_policy(CK / "dp_final" / "best.pt").reseed(0), DEV_SEEDS, threshold=None)[0]]
    for threshold in [0.80, 0.85, 0.90]:
        for fine in PRECISION_GRID:
            p = _precision_policy(threshold, fine)
            row = run(p.reseed(0), DEV_SEEDS, **_precision_tags(p, threshold, fine))[0]
            row["precise_call_frac"] = p.calls["precise"] / max(1, sum(p.calls.values()))
            rows.append(row)
    save("precision", rows)


def _best_dev_setting():
    """The precision setting with the highest dev success in precision.csv."""
    dev = pd.read_csv(RES / "precision.csv").dropna(subset=["threshold"])
    best = dev.sort_values(["success_rate", "mean_max_reward"], ascending=False).iloc[0]
    fine = dict(action_horizon=int(best.fine_ta), sampler=best.fine_sampler, sample_steps=int(best.fine_steps))
    print("best dev setting:", float(best.threshold), fine)
    return float(best.threshold), fine


def _compare(rows, eps, seeds_name, seeds, sample_seed, threshold, fine):
    """dp_final and dp_final+precision on the same seeds with the same sampling seed."""
    base = load_policy(CK / "dp_final" / "best.pt")
    r, e = run(base.reseed(sample_seed), seeds, model="dp_final", seed_set=seeds_name, sample_seed=sample_seed)
    rows.append(r), eps.append(e)
    p = _precision_policy(threshold, fine)
    r, e = run(p.reseed(sample_seed), seeds, model="dp_final+precision", seed_set=seeds_name, sample_seed=sample_seed,
               **_precision_tags(p, threshold, fine))
    rows.append(r), eps.append(e)


def exp_precision_final():
    """Best dev setting from precision.csv vs. dp_final on the test seeds
    (3 sampling seeds, as in `main`) and on the fresh seeds."""
    from pusht_dp.evaluate import FRESH_SEEDS
    threshold, fine = _best_dev_setting()
    rows, eps = [], []
    for seeds_name, seeds, sample_seeds in [("test", TEST_SEEDS, range(3)), ("fresh", FRESH_SEEDS, range(1))]:
        for s in sample_seeds:
            _compare(rows, eps, seeds_name, seeds, s, threshold, fine)
    save("precision_final", rows, eps)


def exp_precision_extra():
    """Same comparison as precision_final on 500 more layouts never used for
    anything else, to narrow the interval on the gain. Separate output files."""
    from pusht_dp.evaluate import EXTRA_SEEDS
    threshold, fine = _best_dev_setting()
    rows, eps = [], []
    _compare(rows, eps, "extra", EXTRA_SEEDS, 0, threshold, fine)
    save("precision_extra", rows, eps)


def exp_history_mlp():
    """Observation-history ablation for the single-step MLP: 1, 2 or 4 observed frames,
    plus a same-size control that repeats the current frame. 3 training seeds each.
    Train first: scripts/train.py <preset> [--seed s --name <preset>_s<s>]."""
    rows = []
    for name in ["mlp_single", "mlp_h2", "mlp_h4", "mlp_repeat4"]:
        for s in range(3):
            d = CK / (name if s == 0 else f"{name}_s{s}")
            if not (d / "model.pt").exists():
                print("skip", d)
                continue
            val = json.loads((d / "history.json").read_text())["val_loss"][-1]
            rows.append(run(load_policy(d / "model.pt"), DEV_SEEDS, model=name, train_seed=s, val_mse=val)[0])
    save("history_mlp", rows)


def exp_failures():
    """Failure analysis of the final model on the test seeds: where do episodes stall?"""
    from pusht_dp import failures
    f = CK / "dp_final" / "best.pt"
    if not f.exists():
        print("skip: needs", f)
        return
    p = load_policy(f)
    tables, traces = [], {}
    for s in range(3):
        r = evaluate(p.reseed(s), TEST_SEEDS)
        tables.append(failures.episode_table(r).assign(sample_seed=s))
        for seed, c, ok in zip(r["seeds"], r["coverage"], r["success"]):
            if not ok:  # keep the traces of failed episodes for the notebook's plot
                traces[f"{s}_{seed}"] = np.round(c, 4).tolist()
    eps = pd.concat(tables)
    eps.to_csv(RES / "failures_episodes.csv", index=False)
    pd.DataFrame([failures.summarize(eps)]).to_csv(RES / "failures.csv", index=False)
    (RES / "failures_traces.json").write_text(json.dumps(traces))
    print(failures.summarize(eps))


def copy_histories():
    """Mirror training curves into results/ (checkpoints/ is not committed)."""
    import shutil
    for f in CK.glob("*/history.json"):
        shutil.copy(f, RES / f"history_{f.parent.name}.json")


EXPERIMENTS = {"histories": copy_histories, "select": exp_select, "main": exp_main, "horizon": exp_horizon, "sampler": exp_sampler, "ema": exp_ema,
               "training_length": exp_training_length, "ablations": exp_ablations,
               "precision": exp_precision, "precision_final": exp_precision_final,
               "precision_extra": exp_precision_extra,
               "history_mlp": exp_history_mlp, "failures": exp_failures,
               "multiseed": exp_multiseed, "sampling_noise": exp_sampling_noise}

if __name__ == "__main__":
    for name in sys.argv[1:] or EXPERIMENTS:
        print(f"=== {name}")
        EXPERIMENTS[name]()
