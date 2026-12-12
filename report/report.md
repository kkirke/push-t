# Diffusion Policy on Push-T from keypoints

EE 344 final project. Brian Chen, Dash Riley, James Baek, Kaiqi Wang, Kaylee Kirkelie.
Code, notebook and results: <https://github.com/kkirke/push-t>. Every number below is computed in
`notebooks/results.ipynb` from the files in `results/`, which also has the experiments we only summarize here.

**Abstract.** We train a diffusion policy (Chi et al., 2023) on Push-T from keypoint observations and compare
it with mean-squared-error (MSE) regression on the same 206 demonstrations. The tuned policy reaches 83% success
on 100 held-out test starts (80% on 200 more), and 80 ± 3% over four training runs, against 13% for the best
MSE baseline. The main lessons came from tuning: validation loss is a poor guide for choosing a checkpoint because errors compound in closed loop,
success follows an inverted U in the number of actions executed before replanning, and most remaining failures are near
misses in the final alignment. With three training seeds per setting, training and sampling noise are as large
as the effects of our architecture ablations, and none of them is significant.

## 1. Introduction and related work

Push-T (Florence et al., 2021) is a planar object manipulation task in robotics: a circular pusher
slides a T-shaped block onto a fixed target. The
demonstrations are multimodal: to rotate the block a person may push either side, and both work. Regression
averages the two, while a diffusion model learns the whole action distribution and samples one mode. Our policy
follows Chi et al. (2023). A temporal U-Net, conditioned on the observations through FiLM (Perez et al., 2018),
learns to predict the noise added to a chunk of 16 future actions (DDPM, Ho et al., 2020, with the cosine
schedule of Nichol and Dhariwal, 2021), and we sample with DDIM (Song et al., 2021), which needs far fewer
denoising steps. Only the first few actions of each chunk are executed before replanning, the receding-horizon
idea of model predictive control. Unlike Chi et al., who also use images, we use keypoints only and a much smaller
compute budget, and we report success rate as well as mean max reward, to separate finishing the task from getting close.

## 2. Setup and methods

We use `lerobot/pusht_keypoints` (206 human demonstrations, 25,650 frames at 10 Hz). An observation is 18
numbers: the pusher's (x, y) and 8 keypoints of the block. These keypoints are handcrafted features that the
simulator reports exactly, so our task has no perception problem, unlike the image-based version. An action is
the (x, y) target of the pusher, and validation splits are by episode. In `gym-pusht` the reward is the fraction of the target covered, divided by
0.95 and clipped to 1. An episode succeeds once coverage exceeds 95% and lasts at most 300 steps. We report the
paper's mean max reward and the success rate, since an episode stuck at 90% coverage scores 0.95 without
finishing the task. Each simulator seed fixes one start. Tuning of the main model used 200 dev seeds (50 for quick sweeps), and
the headline uses 100 test seeds that no tuning decision saw; we reused them later only for the replications
in Sections 3 and 5. Diffusion sampling is random, so diffusion results on test seeds pool 3 sampling seeds (seeds of the
denoising noise) over the same starts, which makes their 95% Wilson intervals somewhat optimistic.

All policies in the main pipeline share data loading, normalization to [−1, 1] and evaluation. The MSE baselines are a linear map,
an MLP (3 × 256) from the current observation to the next action, and a chunked MLP with the diffusion policy's
inputs and outputs (2 observations in, 16 relative actions out, 8 executed), which separates the effect of
chunking from that of the diffusion objective. The diffusion policy is a 16.6M-parameter 1D U-Net (channels
128/256/512) with K = 100 noise levels and 16-step DDIM. It sees 2 observations, predicts 16 actions relative
to the pusher and executes Ta of them. It is trained with AdamW (lr 1e-4, cosine decay) and evaluated with EMA
weights. `dp` uses the paper's defaults (Ta = 8, 500 epochs); `dp_final` uses Ta = 4, 250 epochs and all demonstrations, with the
checkpoint (saved every 25 epochs) chosen by dev success. A second, independent implementation with a 284K U-Net
and a different recipe (3 observations, z-score inputs, Adam at a fixed lr 1e-3, 100-step DDIM; 58% on its
own held-out seeds, mean of 3 runs) lets us check which findings hold across very different models.

## 3. Results

| Policy (test seeds, 3 sampling seeds for diffusion) | Mean max reward | Success (95% CI) |
| ------------------------------------------- | -----------: | ---------------: |
| Random / linear (MSE) | 0.13 / 0.12 | 0% (0–4%) |
| MLP (MSE) | 0.53 | 2% (1–7%) |
| MLP + chunking (MSE) | 0.64 | 13% (8–21%) |
| Diffusion, paper defaults (`dp`) | 0.92 | 50% (45–56%) |
| **Diffusion, tuned (`dp_final`)** | **0.96** | **83% (78–87%)** |

Chunking alone takes the MLP from 2% to 13%, but the same inputs and outputs trained as a diffusion model reach
50% even with untuned defaults, so most of the gain comes from the generative objective. The tuned policy's 83%
pools 300 episodes (77%, 85% and 86% for the three sampling seeds). It reproduces in a fresh process, gives 80%
on 200 further unseen seeds, and 78% when 50 episodes run one at a time instead of in a batch (ruling out a bug
in our batched evaluator). Because it is one training run, we retrained `dp_final` with three new seeds and
repeated its protocol (checkpoint chosen on dev). The new models score 82.0%, 76.3% and 78.3% on test, so `dp_final` reaches
79.8 ± 3.0% (mean ± sd) over four runs. Sampling alone moves a model a lot: one of them scores 68% with one
sampling seed and 84% with another on the same 100 starts. We take about 80% as our result. Chi et al. (2023) report 0.95 (best checkpoint) for
their CNN policy on keypoints against our 0.96, although normalization and evaluation differ.

## 4. What mattered

**Validation loss does not pick good checkpoints.** Our first notebook kept the lowest-validation-loss
checkpoint, which Brian noticed was always near epoch 42, so longer training never changed the model. For the
`dp` run (500 epochs, Ta = 8), validation loss is lowest at epoch 41 while dev success climbs from 34% at
epoch 50 to 69% at epoch 200 and then declines (Figure 1a). For the 284K U-Net, the best-validation checkpoint
gets 23% on held-out seeds and the final weights 56%, despite 25% higher loss (Figure 1b). That success is a
threshold event does not explain this by itself: in logistic regression a correct label is also a threshold
event, yet lower held-out loss usually means fewer errors, because each prediction is scored once, on an input
drawn from the same distribution as the training data. Our policy instead runs in closed loop. Each action changes the next state, so small errors lead to
states the demonstrations never visit, where errors compound (covariate shift; Ross et al., 2011), while
validation loss is measured only on human states. It also averages over all noise levels and frames, while success depends on a few alignment steps near the goal. We
now choose checkpoints by dev success. For `dp_final` it was flat at 78–83% between epochs 100 and 225, so
training well past the loss minimum matters more than the exact epoch. Stopping near epoch 175 instead of 500
and Ta = 4 instead of 8, plus the 10% of demonstrations `dp` held out, take `dp` (50%) to `dp_final` (83%).

![(a) Validation loss (grey) and dev success (blue) of the 16.6M U-Net (`dp`) over 500 epochs; the dotted line marks the validation-loss minimum. (b) Held-out success (95% CI) of three 284K U-Net checkpoints against their validation loss. In both, lower loss does not mean higher success.](figures/val_loss_vs_success.png){width=80%}

**How many actions to execute before replanning.** On the final weights of `dp`, success follows an inverted U in Ta (Figure 2):
49% at Ta = 1, 57.5% at 2, 61% at 4, then 51% at 8 and 47% at 15 (dev seeds). Shorter commitments help down to Ta = 4; below that the returns turn
negative, while the cost keeps rising, since Ta = 1 calls the 16-step sampler four times as often as Ta = 4. Long commitments still
bring the block close (mean max reward peaks at Ta = 8) but miss the final alignment, which needs frequent small
corrections. Replanning every step may let consecutive plans switch modes and make the pusher jitter (not measured). The right Ta depends on the model: the chunked MLP peaks at 8, and the 284K U-Net does
best at Ta = 1 (70%), perhaps because its samples are more consistent from step to step.

![Dev success against the number of actions executed before replanning (Ta) for the 16.6M U-Net, the chunked MLP and the 284K U-Net.](figures/action_horizon.png){width=48%}

**Other tuning results** (notebook sections 4–7). Anything from 4 to 32 DDIM steps gives similar success, and
EMA made no measurable difference. Giving the single-step MLP 2 or 4 observation frames cut validation MSE by
more than 4x but did not help in the simulator (mean max reward 0.48, 0.37, 0.49 for 1, 2, 4 frames, 3 seeds
each): again, offline loss does not predict closed-loop success. Oversampling the last 25% of
each demonstration helped the 284K U-Net in both comparisons (28% → 42% at 80 epochs on dev, 52% → 56% at 300 on held-out
seeds), but within single-run noise. Brian trained a 16.7M U-Net, about `dp_final`'s size, with the 284K implementation's recipe, and it matched
the 284K U-Net (58% on 50 fresh seeds, ±13 points), so `dp_final`'s recipe and Ta = 4 seem to matter more
than capacity.

**Architecture ablations with three training seeds.** Following the feedback on our draft, we retrained each
ablation of `dp_250` with 3 training seeds. `dp_250` is `dp_final` trained on 90% of the demonstrations
(`dp_final` uses all) and evaluated at its final epoch, so it scores below `dp_final`, whose own final epoch
scored 72.5% on dev. The training seeds change the
initialization, batch order and validation split. All models see the same 200 dev starts, so we compare them
start by start and count, out of 600 pairs (3 seeds × 200 starts), the starts that only one model solves
(paired 95% interval in points and exact McNemar test, both treating pairs as independent; Figure 3).

| Change from `dp_250` | Params | Mean ± sd | Only ref. / this | Ref. − this (95% CI) | p |
| --------------------------- | -----: | ------------: | ----------------: | ----------------------: | ---: |
| none (reference) | 16.6M | 68.3 ± 3.8% | | | |
| 1 observation frame | 16.4M | 64.3 ± 8.5% | 132 / 108 | +4.0 (−1.1, 9.1) | 0.14 |
| small U-Net (half width) | 4.5M | 69.0 ± 4.6% | 119 / 123 | −0.7 (−5.7, 4.4) | 0.85 |
| absolute actions | 16.6M | 63.5 ± 2.2% | 140 / 111 | +4.8 (−0.3, 10.0) | 0.08 |

Relative actions probably help a little (absolute actions score lower for two of three seeds), and a 3.6x smaller U-Net shows no measurable loss.
Training seed matters as much as these choices: the 1-frame model ranges from 54.5% to 69.5%, and one of its
seeds alone is 17.5 points worse than the reference (p < 0.001) while the other two are slightly better, so a
single run would have produced a false "significant" result. Pairing helped less than expected, because a
model evaluated twice with different sampling seeds already disagrees with itself on 35–38% of starts. A smaller model is one way to regularize, but the 4.5M U-Net varied
across seeds as much as the reference (sd 4.6 against 3.8 points).

![(a) Success over 3 training seeds: bars are means, dots are seeds, error bars one sd. (b) Reference minus each ablation over 600 pairs (3 seeds × 200 starts), with 95% intervals; the orange row compares each reference model with itself under another sampling seed.](figures/multiseed.png){width=76%}

## 5. How the policy fails

We bucket each episode by its best coverage: success (> 95%), near miss (85–95%), partial (50–85%) or far
(< 50%). Peak coverage of a failed episode is 0.95 × its max reward, so the buckets come from the saved evaluations.

| Policy (test seeds) | Success | Near miss | Partial | Far |
| ------------------------ | ------: | ------: | ------: | ------: |
| MLP + chunking (MSE) | 13% | 34% | 15% | 38% |
| Diffusion, paper defaults | 50% | 41% | 2% | 7% |
| Diffusion, tuned | 83% | 12% | 1% | 4% |

The MLP often never gets the block close, while diffusion almost always does, and tuning mainly turned near
misses into successes. We then re-ran `dp_final` on the test seeds with per-step coverage recorded (Figure 4). Of its 52 failed
episodes (out of 300), a typical near miss reaches 85–94% by step 100–150 and then makes small corrections in that band until the episode ends. Only 8 of
the 52 are still improving in their last 30 steps, so they are stuck rather than slow.

![Goal coverage over time for the 52 failed test episodes of `dp_final`, by failure type; the dashed line is the 95% success threshold.](figures/dp_final_failure_traces.png){width=52%}

James tested whether planning more finely near the goal helps. `PrecisionPolicy` switches to Ta = 1 once
coverage, computed from the observed keypoints, passes 80% (the best of 9 settings on dev, which flatters it). On the original
`dp_final`, over 1,000 held-out episodes on a Colab GPU, it raised success from 78.8% to 82.1% (only base / only precision 111 / 144; +3.3 points, 95% CI 0.1 to 6.5
by resampling starts; McNemar p = 0.045) and cut near misses from 165 to 135. On our three retrained models (900 paired test episodes),
the gain shrank to +0.8 points (125 / 132; −2.7 to 4.1, p = 0.71) and near misses barely moved (167 → 158), and switching to 100-step DDPM (Ta unchanged) from 80% coverage lost 3.3 points
(153 / 123; −7.1 to 0.4, p = 0.08). The gain did not replicate, so it is at most small, and more careful sampling from the same model does
not seem to fix the near misses.

## 6. Limitations

Most of Section 4 compares single training runs. Compute was the bottleneck: without a dedicated GPU, one 16.6M
model took about 36 minutes to train on our laptops or Colab, and each comparison needs several. A desktop GPU in the last week let us run the seed studies above, which showed that training and
sampling noise are as large as many effects we report. Hardware adds variation too: on the same 300 test
episodes, the same checkpoint scored 83% on our machine and 77.7% on a Colab T4. Keypoints remove perception, so our numbers are not
comparable to image-based results. Next we would evaluate with many more starts and sampling seeds, try
stronger regularization (dropout, more weight decay) against the run-to-run variance, and test
whether diffusion's advantage really comes from committing to one mode, by measuring how often consecutive plans
switch sides of the block.

## 7. Contributions

- **Kaiqi Wang:** wrote an independent diffusion-policy implementation (284K U-Net, batched evaluation, tests)
  and merged the two codebases. Ran the checkpoint-selection, Ta, sampler, late-weighting and seed experiments,
  the observation-history MLP ablation and the near-miss analysis. For the final version ran the three-seed
  ablations with paired statistics (`stats.py`), the sampling-noise control and the retraining of `dp_final`
  that tested the precision phase. Wrote the notebook and the report.
- **Kaylee Kirkelie:** built the project scaffolding and the main pipeline in `src/pusht_dp` (FiLM U-Net,
  DDPM/DDIM samplers, batched evaluator), ran the tuning that produced `dp_final` and its held-out evaluations,
  and the first pass of the architecture ablations.
- **Brian Chen:** wrote the first MLP and linear baselines, fixed the out-of-bounds action bug in evaluation,
  found that our training script always returned the epoch-42 checkpoint, and ran the model-size comparison.
- **Dash Riley:** wrote the literature review and related work, organized meetings, built an early end-to-end
  notebook that introduced late-step weighting, and suggested that failures happen in the last few moves.
- **James Baek:** implemented the precision final phase with per-environment action queues in `evaluate()`,
  tuned it on dev seeds and evaluated it on 1,000 held-out episodes.

## References

Chi et al. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* RSS 2023. \
Florence et al. *Implicit Behavioral Cloning.* CoRL 2021. \
Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. \
Nichol, Dhariwal. *Improved Denoising Diffusion Probabilistic Models.* ICML 2021. \
Perez et al. *FiLM: Visual Reasoning with a General Conditioning Layer.* AAAI 2018. \
Ross, Gordon, Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning.* AISTATS 2011. \
Song, Meng, Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021.
