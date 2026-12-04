# Diffusion policy: training length, checkpoint choice, and why it misses

Code: `pusht/diffusion_policy.py` (train / eval) and `pusht/near_miss.py` (failure analysis).
The model is the temporal U-Net + EMA from the group notebook (`PushT_Compact_Group.ipynb`):
3-step observation history, 16-step action chunk relative to the agent, cosine schedule with
T = 100, DDIM sampling, EMA decay 0.995, Adam lr 1e-3, batch 256. "late3x" samples the last 25 %
of each demonstration 3x as often during training; "uniform" does not.

## Seed sets

| Seeds | Use |
| --- | --- |
| 100000–100049 | the repo's standard set (`common.EVAL_SEEDS`), used for the linear and MLP baselines |
| 300000–300099 | development: checkpoint and inference-setting comparisons |
| 400000–400099 | held out: touched once, for the final numbers below |

Success = T-block coverage > 0.95 at any step within 300 steps (gym-pusht's definition). Reward is
`min(coverage / 0.95, 1)`; "max reward" is its per-episode maximum averaged over episodes.
95 % intervals are Wilson intervals over episodes.

## Headline results

| Policy | Seeds | Mean max reward | Success | 95 % CI |
| --- | --- | ---: | ---: | --- |
| Linear regression (Brian) | 100000–049 | 0.146 | 0 % | |
| MLP, 1 step (Brian) | 100000–049 | 0.504 | 10 % | |
| Diffusion, late3x, 300 ep, final EMA, training seed 0 | 100000–049 | 0.940 | 74 % | 60–84 % |
| ″ training seed 1 | 100000–049 | 0.897 | 64 % | 50–76 % |
| ″ training seed 2 | 100000–049 | 0.994 | 66 % | 52–78 % |
| **″ seeds 0/1/2 pooled (300 episodes)** | **400000–099 (held out)** | **0.918** | **58 %** | **52–63 %** |

On the held-out set the three training seeds give 56 %, 57 % and 60 %. The development set gave
70 % for seed 0, so the held-out number is the one to report.

## 1. Train longer and keep the final EMA weights

The notebook's training loop restored the weights with the lowest validation noise-prediction loss.
That minimum is around epoch 50 in every run, so 80- and 200-epoch runs returned the same model.
Here we train for 300 epochs and save both. Training seed 0, late3x, execution horizon 1, 100 DDIM steps:

| Checkpoint | Validation loss | Success, dev (50) | Success, standard (50) | Success, held out (100) |
| --- | ---: | ---: | ---: | ---: |
| Lowest validation loss (epoch 53) | **0.094** | 38 % | 40 % | 23 % |
| Final EMA, epoch 80 | 0.096 | 42 % | 34 % | 46 % |
| Final EMA, epoch 300 | 0.119 | **76 %** | **74 %** | **56 %** |

![validation loss vs success](diffusion/figures/val_loss_vs_success.png)

Validation loss rises by about a quarter between epoch 53 and epoch 300, but held-out success
more than doubles. Per-step noise-prediction error on held-out demonstrations does not measure
closed-loop performance. The MLP history ablation (`observation_history.md`) shows the same pattern:
lower validation MSE, worse simulator reward.

## 2. Late-episode oversampling: a small effect at most

| Weighting | Epochs | Success, held out (100) | Success, standard (50) |
| --- | ---: | ---: | ---: |
| uniform | 300 | 52 % | 56 % |
| late3x | 300 | 56 % (57–60 % for seeds 1–2) | 74 % |

At 80 epochs, on the development set: uniform 28 %, late3x 42 %. The direction is consistent, but
with one training seed per setting and intervals of about ±10 points, we cannot claim a reliable
improvement. The earlier 20 % → 40 % comparison was on 10 seeds (2 vs 4 successes).

## 3. Inference settings

Late3x, 300 epochs, final EMA, development seeds 300000–300099:

| Execution horizon | DDIM steps | Mean max reward | Success |
| ---: | ---: | ---: | ---: |
| 1 | 100 | 0.936 | **70 %** |
| 2 | 100 | 0.954 | 63 % |
| 4 | 100 | 0.936 | 56 % |
| 8 | 100 | 0.963 | 53 % |
| 1 | 25 | 0.930 | 45 % |
| 1 | 10 | 0.505 | 2 % |

Replanning at every step helps finish the task, even though max reward is about the same for every
execution horizon. Reducing denoising steps costs success quickly. With T = 100, 10 DDIM steps are
too coarse for this model.

## 4. What the failures look like

`python -m pusht.near_miss <eval files>` sorts each episode by its peak coverage. Development seeds:

| Model | Success | Near miss (peak 0.85–0.95) | Partial (0.5–0.85) | Far (< 0.5) |
| --- | ---: | ---: | ---: | ---: |
| uniform, 80 ep | 14 | 30 | 4 | 2 |
| late3x, 80 ep | 21 | 22 | 3 | 4 |
| late3x, 300 ep (300000–049) | 38 | 10 | 0 | 2 |
| late3x, 300 ep (300050–099) | 32 | 13 | 1 | 4 |

![near-miss traces](diffusion/figures/near_miss_late3x_e300.png)

- Almost all failures are near misses. The policy brings the T close to the goal and then fails to
  finish. Longer training mainly turns near misses into successes.
- Near-miss episodes typically reach about 0.9 coverage well before the time limit. They then
  make small corrections in the 0.75–0.94 range and do not get past 0.95. Occasionally a
  correction pushes the block out of the goal entirely.
- About a third of failures are still improving in the last 30 steps. Successful episodes take
  a median of about 185–200 of their 300 steps, so some failures are also slow, not only stuck.

These point to the final fine-alignment phase as the remaining problem. Next steps: more training
or a larger model; a higher-precision final phase, e.g. more denoising steps once coverage is high;
an observation horizon of 2 and an action horizon of 8, as in the Diffusion Policy paper.

## Reproduce

```sh
python -m pusht.diffusion_policy train --weighting late3x --epochs 300 --seed 0   # ~5 min on an M4 Pro (MPS)
python -m pusht.diffusion_policy eval --ckpt outputs/diffusion/late3x_e300_s0.pt --seeds 400000:400100   # ~45 s
python -m pusht.near_miss outputs/diffusion/eval_*.json --videos 2
```

Summaries of every evaluation run are in `diffusion/eval_summaries.json`. Failure statistics are in
`diffusion/near_miss_summary.json`, and training curves are in `diffusion/trainlog_*.json`.
Checkpoints, per-episode traces, and near-miss videos are written to the gitignored `outputs/` folder.
