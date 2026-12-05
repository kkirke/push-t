"""Train a policy from a named preset.

    uv run python scripts/train.py dp                 # main diffusion policy
    uv run python scripts/train.py mlp_single         # regression baseline
    uv run python scripts/train.py dp --epochs 10     # quick smoke test
    uv run python scripts/train.py --list

Checkpoints go to checkpoints/<preset>/ (model.pt, model_raw.pt, history.json).
"""

import argparse
import dataclasses

from pusht_dp.policy import Config, train

PRESETS = {
    # Baselines: same data and evaluation, MSE regression instead of diffusion.
    "linear": Config(name="linear", kind="mlp", obs_horizon=1, pred_horizon=1, action_horizon=1,
                     relative_actions=False, extra={"mlp_depth": 0}, lr=1e-3, epochs=100, use_ema=False),
    "mlp_single": Config(name="mlp_single", kind="mlp", obs_horizon=1, pred_horizon=1, action_horizon=1,
                         relative_actions=False, lr=1e-3, epochs=100, use_ema=False),
    # Observation-history ablation for the single-step MLP (Kaiqi): same target
    # (the current action), 1 / 2 / 4 observed frames, plus a same-size control
    # that repeats the current frame 4 times. Train seeds 0-2 with --seed/--name.
    "mlp_h2": Config(name="mlp_h2", kind="mlp", obs_horizon=2, pred_horizon=2, action_horizon=1,
                     relative_actions=False, lr=1e-3, epochs=100, use_ema=False, extra={"current_only": True}),
    "mlp_h4": Config(name="mlp_h4", kind="mlp", obs_horizon=4, pred_horizon=4, action_horizon=1,
                     relative_actions=False, lr=1e-3, epochs=100, use_ema=False, extra={"current_only": True}),
    "mlp_repeat4": Config(name="mlp_repeat4", kind="mlp", obs_horizon=4, pred_horizon=4, action_horizon=1,
                          relative_actions=False, lr=1e-3, epochs=100, use_ema=False,
                          extra={"current_only": True, "repeat_current": True}),
    "mlp_chunk": Config(name="mlp_chunk", kind="mlp", lr=1e-3, epochs=300, use_ema=False),
    # First diffusion run: paper defaults, 500 epochs, intermediate checkpoints
    # for the "training length vs success" curve. It showed that success peaks
    # around epoch 200-250 and that executing Ta=4 actions beats Ta=8.
    "dp": Config(name="dp", checkpoint_every=50),
    # Final model: the tuned settings, trained on all 206 demos (no val split).
    "dp_final": Config(name="dp_final", epochs=250, action_horizon=4, val_frac=0.0, checkpoint_every=25),
    # Ablations at the tuned settings; each changes one thing relative to dp_250.
    "dp_250": Config(name="dp_250", epochs=250, action_horizon=4),
    "dp_absolute": Config(name="dp_absolute", epochs=250, action_horizon=4, relative_actions=False),
    "dp_obs1": Config(name="dp_obs1", epochs=250, action_horizon=4, obs_horizon=1),
    "dp_small": Config(name="dp_small", epochs=250, action_horizon=4, down_dims=(64, 128, 256)),
}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("preset", nargs="?", choices=PRESETS)
    p.add_argument("--epochs", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--name", help="override the run name / output folder")
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    if args.list or not args.preset:
        for k, v in PRESETS.items():
            print(f"{k:12s} {v}")
        raise SystemExit
    cfg = PRESETS[args.preset]
    overrides = {k: v for k, v in {"epochs": args.epochs, "seed": args.seed, "name": args.name}.items() if v is not None}
    cfg = dataclasses.replace(cfg, **overrides)
    train(cfg, args.out)
