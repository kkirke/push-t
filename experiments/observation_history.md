# Does observation history help the Push-T MLP?

This experiment extends Brian's MLP from commit `be5041a`. It keeps his action clipping, episode split, three hidden layers of 256 units, Adam learning rate 0.001, batch size 256, and 100 training epochs. It does not implement attention, a Transformer, or diffusion.

## Question

The current observation describes positions but does not explicitly describe motion. Can a short history help the MLP choose a better next action?

We compare:

- `history1`: the current observation, 18 inputs.
- `history2`: previous and current observations, 36 inputs.
- `history4`: the last four observations, 72 inputs.
- `repeat4`: the current observation repeated four times, 72 inputs. This has exactly the same network size as history4 but no extra temporal information. It is a useful control, although repeated inputs also affect optimization.

Each output is still one target position, with two coordinates. The target for a window ending at time t is action t. No future frames are inputs. At the start of an episode we repeat its first observation to fill the window. Online execution follows the same rule and clears history at each reset.

## Comparison rules

All variants use the same 186/20 episode training/validation split (split seed 0). StandardScaler is fitted only on training observations and actions. The same observation scaler is applied at every history position. Models use training seeds 0, 1, and 2 and a separate DataLoader generator so batch order is identical across variants for each seed. All use their last epoch; no checkpoint is selected from simulator scores.

All variants are evaluated on environment seeds 200000–200049, separate from the earlier 100000-series development episodes. Each episode has a 300-step limit. Once inspected, these scores are development evidence; a later tuned final comparison should reserve another seed set.

The single-step run matches Brian's architecture and main training settings, but this experiment uses independent batch-order RNG and a different evaluation seed set. Its results should not be presented as a numerical rerun of Brian's original script.

## Run

Use the repo's experiment environment with PyTorch, scikit-learn, datasets, gym-pusht, NumPy, matplotlib, and pytest installed. On macOS, follow the README's headless OpenCV advice.

```sh
python -m pytest tests/test_history_mlp.py -q
python -m pusht.history_mlp --repeat-control
```

A shorter pipeline check is available with `--epochs 1 --seeds 0 --eval-episodes 2 --output outputs/history_smoke`. Do not compare that score with a full run.

Full outputs are in `outputs/history_mlp/`: checkpoints, per-epoch training/validation losses, per-episode rewards, seed IDs, summary.json, and comparison.png. The notebook in this folder reads these outputs and summarizes them; it does not retrain models when opened.

## Files changed

- `pusht/history_mlp.py`: window construction, MLP training, stateful policy, matched comparison, and local outputs.
- `pusht/common.py`: calls an optional policy.reset() at each episode start. Brian's ordinary function policies continue to work as before.
- `tests/test_history_mlp.py`: episode boundaries, training/online alignment, repeat-current control, and evaluation resets.

## Initial results

Three training seeds, 50 shared environment seeds per model, 100 epochs:

| Input | Mean max reward averaged over training seeds | Average success rate | Mean validation MSE |
| --- | ---: | ---: | ---: |
| Current observation | 0.382 | 3.3% | 0.02931 |
| Last 2 observations | 0.216 | 0% | 0.00791 |
| Last 4 observations | 0.168 | 0% | 0.00947 |
| Current observation repeated 4 times | 0.461 | 6.0% | 0.03017 |

History reduced validation action error but worsened simulator performance in all three training seeds relative to the single-step model. The four-step model also lost to the same-size repeated-current control in all three seeds. These runs do not support replacing the current single-step policy with simple concatenated history. They do not show that all uses of temporal information are unhelpful.

The simulator warned about some reset observations lying outside its declared observation space. All 12 runs completed using the same initial conditions. Raw results and the package versions used for this local run are preserved in `experiments/results/`; the notebook reads that saved snapshot. Model checkpoints and rerun outputs remain in the gitignored `outputs/` folder.
