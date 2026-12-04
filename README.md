# push-t

For practice building reproducible training pipelines: look into Coreweave (formerly called Weights & Biases).

For understanding how diffusion models actually work: there is a relatively advanced but really good tutorial on diffusion by Stanley Chan, as well as some nice video lectures by Yutong He (https://kellyyutonghe.github.io/10799S26/schedule/)

For compute: UW students get 100 free Google Colab credits. You can also use Colab resources to run Python code that you develop locally (see https://github.com/googlecolab/google-colab-cli).

## Setup

```bash
conda create -n pusht python=3.10 -y
conda activate pusht
pip install torch datasets gym-pusht scikit-learn matplotlib "imageio[ffmpeg]" tqdm
# opencv-python and pygame both bundle SDL2 on macOS; keep only the headless OpenCV
pip uninstall -y opencv-python && pip install --force-reinstall --no-deps opencv-python-headless==4.12.0.88
python scripts/smoke_test.py
```

`requirements.txt` pins the exact versions that were tested (macOS arm64, Python 3.10).

Image-free dataset: `lerobot/pusht_keypoints` (206 episodes, 25,650 frames, 10 Hz).
Matching env: `gym.make("gym_pusht/PushT-v0", obs_type="environment_state_agent_pos")`.

## Experiments (`pusht/`)

Run from the repo root with the `pusht` conda env active. Outputs (plots, videos, `results.json`) go to `outputs/`.

| Command | Model | Run time (CPU) |
| --- | --- | --- |
| `python -m pusht.linear_baseline` | Linear regression (scikit-learn), features → action | ~15 s |
| `python -m pusht.mlp_baseline` | 3-layer MLP trained with MSE loss | ~65 s |
| `python -m pusht.toy_diffusion` | DDPM on two 2D clusters vs. MSE regression | ~20 s |
| `python -m pusht.diffusion_policy train` | Diffusion policy: temporal U-Net + EMA over 16-step action chunks | ~5 min / 300 epochs (MPS) |
| `python -m pusht.diffusion_policy eval --ckpt ...` | Batched simulator evaluation, 100 seeds | ~45 s |
| `python -m pusht.near_miss outputs/diffusion/eval_*.json` | Failure analysis: peak-coverage buckets, traces, videos | ~5 s |

`pusht/common.py` loads the data, makes the train/validation split by episode, and evaluates a policy in the simulator: mean max reward over seeds 100000–100049, the same metric as the Diffusion Policy paper.

## Results so far

| Policy | Mean max reward | Success |
| --- | ---: | ---: |
| Linear regression | 0.146 | 0 % |
| MLP, 1 step | 0.504 | 10 % |
| Diffusion policy (late3x, 300 epochs, final EMA), 3 training seeds, 100 held-out seeds each | 0.918 | 58 % (95 % CI 52–63 %) |

Linear and MLP use seeds 100000–100049. On the same seeds the diffusion policy reaches 64–74 %
depending on the training seed. See [`experiments/diffusion_policy.md`](experiments/diffusion_policy.md)
for training length, checkpoint choice, inference settings, and the near-miss failure analysis.

## Observation-history MLP experiment

`python -m pusht.history_mlp --repeat-control` compares 1-, 2-, and 4-step
observation histories, plus a repeated-current-observation control. It uses
three training seeds and a shared set of 50 environment starts. See
[`experiments/observation_history.md`](experiments/observation_history.md)
and the accompanying notebook for settings and results.

Run `python -m pytest tests/test_history_mlp.py -q` to check window boundaries
and online history resets. This experiment extends the MLP; it does not add
a diffusion policy.
