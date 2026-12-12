# Results

Produced by `scripts/run_experiments.py`, which loads checkpoints trained by `scripts/train.py`.
Episode score = max reward over the episode (goal coverage / 0.95, clipped to 1). Success = coverage > 95%.
Seed sets: **dev** 200000–200199 (all tuning decisions), **test** 100000–100099 (final numbers, held out).
`*_se` columns are standard errors over episodes.

## Headline (test seeds, 100 episodes)

| Model | Mean max reward | Success |
|---|---|---|
| Random | 0.13 | 0% |
| Linear regression (MSE) | 0.12 | 0% |
| MLP (MSE) | 0.53 | 2% |
| MLP + action chunking (MSE) | 0.64 | 13% |
| Diffusion, paper defaults (`dp`: 500 epochs, Ta=8) | 0.92 | 50% (45 / 55 / 51 over 3 sampling seeds) |
| **Diffusion, tuned (`dp_final`)** | **0.96** | **83% (77 / 85 / 86 over 3 sampling seeds)** |

Independent re-check of `dp_final` (`checkpoints/dp_final/best.pt` = epoch 175):
the test numbers reproduce exactly in a fresh process; on 200 fresh seeds (300000–300199, never used
for anything else) success is 80% (reward 0.95); running 50 test episodes one at a time (unbatched) gives 78%.
Retraining `dp_final` with three more training seeds (same protocol) gives 82.0%, 76.3% and 78.3%, so over
four runs it reaches **79.8 ± 3.0%** (mean ± sd).

## Files

| File | What | Model / seeds |
|---|---|---|
| `main.csv`, `main_episodes.csv` | headline comparison (per-run and per-episode) | all models, test seeds |
| `final_selection.csv` | `dp_final` checkpoint every 25 epochs; best (epoch 175) was copied to `best.pt` | dev, 200 episodes |
| `training_length.csv` | first run `dp`, checkpoint every 50 epochs: success peaks at epoch 200–250 then falls | dev, 200 episodes |
| `horizon.csv` | number of executed actions Ta before replanning (Ta=4 best for diffusion, 8 for MLP chunk) | `dp`, `mlp_chunk`; dev, 200 episodes |
| `ema.csv` | EMA vs. raw weights (no significant difference) | `dp`; dev, 200 episodes |
| `sampler.csv` | DDIM 2–100 steps and DDPM 100 steps | `dp`; dev, **50** episodes (200000–200049). Latency column is inflated: measured while another training job shared the GPU |
| `history_*.json` | per-epoch train / validation loss (`dp_final` has no validation split) | — |
| `history_mlp.csv` | observation-history ablation: MLP with 1 / 2 / 4 frames + repeated-frame control, 3 training seeds each | dev, 200 episodes |
| `failures*.csv`, `failures_traces.json` | failure buckets and coverage traces of `dp_final` (248/300 success, 37 near miss, 4 partial, 11 far) | test, 3 x 100 episodes |
| `ablations.csv` | one change at a time vs. `dp_250` (250 epochs, Ta=4): 1 obs frame, small U-Net, absolute actions; final-epoch EMA weights, 1 training seed each | dev, 200 episodes |
| `multiseed*.csv`, `history_dp_*_s{0,1,2}.json` | report Section 4 ablations with 3 training seeds each (`scripts/multiseed.sh`): per-run results, per-episode outcomes, mean ± sd, paired differences vs. `dp_250` | dev, 200 episodes |
| `sampling_noise.csv` | each `dp_250` seed against itself with sampling seed 1: noise floor for the paired comparison | dev, 200 episodes |
| `final_seeds_s{1,2,3}*.csv`, `final_seeds_select_s{1,2,3}.csv` | `dp_final` retrained with 3 new training seeds (`scripts/final_seeds.sh`): checkpoint selection on dev, then `dp_final`, precision phase (Ta=1 above 80% coverage) and 100-step DDPM above 80% | dev 200 episodes; test 3 x 100 |
| `precision.csv` | precision-phase threshold sweep (James, Colab) | `dp_final`; dev, 200 episodes |
| `precision_final*.csv`, `precision_extra*.csv` | original `dp_final` with and without the precision phase (Colab T4) | test 3 x 100, fresh 300000–300199, extra 500000–500499 |
| `kaiqi/` | summaries from the earlier `pusht/` code in PR #1 (small U-Net, first history-MLP run, near-miss stats) | 300000–300099, 400000–400099 |

`sampler.csv` was measured on `dp`; the `sampler` experiment in `scripts/run_experiments.py` now targets `dp_final`.
