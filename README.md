# push-t: Diffusion Policy on Push-T (keypoints)

EE 344 group project. We train a **diffusion policy** (Chi et al. 2023) on the Push-T task from
keypoint observations ([`lerobot/pusht_keypoints`](https://huggingface.co/datasets/lerobot/pusht_keypoints))
and evaluate it in the [`gym-pusht`](https://github.com/huggingface/gym-pusht) simulator, against MSE
regression baselines.

**Result:** the tuned diffusion policy reaches **0.96 mean max reward and 83% success** on 100 held-out
test episodes (80% on 200 further unseen seeds; 79.8 ± 3.0% over four training runs), vs. 13% for the best
MSE baseline. See
[`results/README.md`](results/README.md) for all numbers and where each one comes from.

Report (5 pages): [`report/report.pdf`](report/report.pdf), source [`report/report.md`](report/report.md). Its tables and figures come from
[`notebooks/results.ipynb`](notebooks/results.ipynb), which only reads `results/` and runs in seconds.

## Setup

Uses [uv](https://docs.astral.sh/uv/), Python 3.12. On Windows/Linux torch comes from the CUDA 13.0 index.

```
uv sync
uv run pytest
```

## Reproduce

```
# 1. train (checkpoints/<preset>/; ~1 min for baselines, ~45 min per diffusion model on an RTX 4050 laptop GPU)
uv run python scripts/train.py linear
uv run python scripts/train.py mlp_single
uv run python scripts/train.py mlp_chunk
uv run python scripts/train.py dp            # first run, paper defaults (500 epochs)
uv run python scripts/train.py dp_final      # final model: 250 epochs, Ta=4, all demos
uv run python scripts/train.py dp_250        # ablation reference + ablations
uv run python scripts/train.py dp_absolute
uv run python scripts/train.py dp_obs1
uv run python scripts/train.py dp_small

# 2. evaluate in the simulator -> results/*.csv
#    "select" picks the dp_final checkpoint on dev seeds and must run before "main"
uv run python scripts/run_experiments.py select main horizon ema training_length sampler ablations
```

`uv run python scripts/train.py --list` shows every preset's full configuration.

The other experiments in the report:

```
# observation-history MLP ablation (3 training seeds each) and the failure analysis
for p in mlp_single mlp_h2 mlp_h4 mlp_repeat4; do
  uv run python scripts/train.py $p
  for s in 1 2; do uv run python scripts/train.py $p --seed $s --name ${p}_s$s; done
done
uv run python scripts/run_experiments.py history_mlp failures

scripts/multiseed.sh                                  # architecture ablations, 3 training seeds (12 trainings)
uv run python scripts/run_experiments.py sampling_noise
scripts/final_seeds.sh                                # dp_final with 3 new training seeds + precision phase
uv run python scripts/run_experiments.py precision precision_final precision_extra   # needs checkpoints/dp_final/best.pt
```

The precision-phase results in `results/precision*.csv` were run on Colab with `notebooks/colab_precision.ipynb`.
The small-U-Net results in `results/kaiqi/` come from the earlier `pusht/` code (PR #1, commit `750eb65`).

Tables and figures: `uv run jupyter nbconvert --to notebook --execute notebooks/results.ipynb` (about 10 s).
The report PDF (5 pages including references, 11pt, A4):

```
cd report && pandoc report.md -o report.pdf --pdf-engine=xelatex --lua-filter tabular.lua -H float.tex \
  -V papersize=a4 -V geometry:margin=1in -V fontsize=11pt -V mainfont="Times New Roman" \
  -V monofont="Menlo" -V monofontoptions="Scale=0.85" -V colorlinks=true --resource-path=.
```

## Layout

```
src/pusht_dp/
  data.py        dataset loading, episode split, [-1,1] normalizer, obs/action windows (relative actions)
  models.py      MLP and conditional 1D U-Net (FiLM)
  diffusion.py   cosine noise schedule, epsilon-prediction loss, DDPM and DDIM samplers
  policy.py      Config, training loop (AdamW, cosine LR, EMA), checkpoints, ChunkPolicy (receding horizon)
  evaluate.py    batched simulator evaluation (all seeds in lockstep), metrics, videos
  failures.py    failure buckets and per-step coverage traces
  precision.py   PrecisionPolicy: switch to finer replanning near the goal
  stats.py       paired comparisons (discordant counts, interval, exact McNemar), mean ± sd over seeds
  plotting.py    shared figure style (colors per model)
scripts/
  train.py            train a preset
  run_experiments.py  every simulator experiment -> results/
  multiseed.sh        architecture ablations with 3 training seeds
  final_seeds.py/.sh  dp_final with 3 new training seeds, checkpoint selection, precision phase
  inspect_data.py, explore_env.py   data / simulator exploration
toy/             2D two-cluster DDPM vs. MSE (motivating example)
notebooks/
  results.ipynb                every table and figure in the report (reads results/ only)
  colab_precision.ipynb        precision-phase runs on Colab
  PushT_Compact_Group.ipynb    earlier iteration (Colab), kept for reference
results/         evaluation CSVs and training histories (committed; see results/README.md)
tests/
```

## Evaluation protocol

Episode score = max reward over the episode (goal coverage / 0.95, clipped to 1), as in the Diffusion
Policy paper. Success = coverage > 95%. Episodes last at most 300 steps. Tuning uses dev seeds
200000–200199; final numbers use held-out test seeds 100000–100099. `evaluate()` runs all seeds in
lockstep with one batched network call per planning step (~1 min for 200 diffusion episodes).

## Resources

- Ho et al. 2020, *Denoising Diffusion Probabilistic Models*
- Song et al. 2021, *Denoising Diffusion Implicit Models*
- Chi et al. 2023, *Diffusion Policy* — https://diffusion-policy.cs.columbia.edu/
- Stanley Chan's diffusion tutorial; Yutong He's lectures (https://kellyyutonghe.github.io/10799S26/schedule/)
