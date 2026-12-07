# Diffusion Policy on Push-T from keypoints

EE 344 final project. Brian Chen, Dash Riley, James Baek, Kaiqi Wang, Kaylee Kirkelie.
Code, notebook and results: <https://github.com/kkirke/push-t>. Every number below is computed in
`notebooks/results.ipynb` from the files in `results/`, which also has the experiments we only summarize here.

**Abstract.** We train a diffusion policy (Chi et al., 2023) on Push-T from keypoint observations and compare
it with mean-squared-error (MSE) regression on the same 206 demonstrations. The tuned policy reaches 83% success
on 100 held-out test starts (80% on 200 more), and 80 ± 3% over four training runs, against 13% for the best
MSE baseline. The main lessons came from tuning: validation loss is a poor guide for choosing a checkpoint,
the number of actions executed before replanning follows an inverted U, and most remaining failures are near
misses in the final alignment. With three training seeds per setting, training and sampling noise are as large
as the effects of our architecture ablations, and none of them is significant.

## 1. Introduction and related work

In Push-T (Florence et al., 2021) a circular pusher slides a T-shaped block onto a fixed target. The
demonstrations are multimodal: to rotate the block a person may push either side, and both work. Regression
averages the two, while a diffusion model learns the whole action distribution and samples one mode. Our policy
follows Chi et al. (2023). A temporal U-Net, conditioned on the observations through FiLM (Perez et al., 2018),
learns to predict the noise added to a chunk of 16 future actions (DDPM, Ho et al., 2020, with the cosine
schedule of Nichol and Dhariwal, 2021), and we sample with DDIM (Song et al., 2021), which needs far fewer
denoising steps. Only the first few actions of each chunk are executed before replanning, the receding-horizon
idea of model predictive control. Unlike Chi et al., we use state observations only and a much smaller compute
budget, and we report success rate as well as mean max reward, to separate finishing the task from getting close.

## 2. Setup and methods

We use `lerobot/pusht_keypoints` (206 human demonstrations, 25,650 frames at 10 Hz). An observation is 18
numbers: the pusher's (x, y) and 8 keypoints of the block. These keypoints are a handcrafted state that the
simulator reports exactly, so our task has no perception problem, unlike the image-based version. An action is
the (x, y) target of the pusher, and validation splits are by episode. In `gym-pusht` the reward is the fraction of the target covered, divided by
0.95 and clipped to 1. An episode succeeds once coverage exceeds 95% and lasts at most 300 steps. We report the
paper's mean max reward and the success rate, since an episode stuck at 90% coverage scores 0.95 without
finishing the task. Each simulator seed fixes one starting layout. Our early numbers came from only 10 seeds, with ±30 points of
uncertainty, so we later separated seeds by purpose:

| Seeds | Use |
| ------------------------ | ------------------------------------------------------------------- |
| 200000–200199 | dev: every tuning decision for the main model (50 of them for quick sweeps) |
| 100000–100099 | test: the headline; reused only for the replications in Sections 3 and 5.1 |
| 300000–300199 | a second unseen set, to re-check the final model and in Section 5.1 |
| 500000–500499 | unused layouts, added only to check the precision comparison (5.1) |
| 300000–300099, 400000–400099 | dev and held-out sets of the 284K implementation |
 Diffusion sampling is random, so diffusion results pool 3 sampling seeds (seeds of the
denoising noise) over the same starts, which makes their 95% Wilson intervals somewhat optimistic.

All policies share data loading, normalization to [−1, 1] and evaluation. The MSE baselines are a linear map,
an MLP (3 × 256) from the current observation to the next action, and a chunked MLP with the diffusion policy's
inputs and outputs (2 observations in, 16 relative actions out, 8 executed), which separates the effect of
chunking from that of the diffusion objective. The diffusion policy is a 16.6M-parameter 1D U-Net (channels
128/256/512) with K = 100 noise levels and 16-step DDIM. It sees 2 observations, predicts 16 actions relative
to the pusher and executes Ta of them. It is trained with AdamW (lr 1e-4, cosine decay) and evaluated with EMA
weights. `dp` uses the paper's defaults (Ta = 8, 500 epochs); `dp_final` uses Ta = 4 and 250 epochs, with the
checkpoint (saved every 25 epochs) chosen by dev success. A second, independent implementation with a 284K U-Net
and a different recipe (3 observations, z-score inputs, Adam at a fixed lr 1e-3, 100-step DDIM; 58% on its
own held-out seeds) lets us check which findings hold across very different models.

## 3. Results

| Policy (test seeds, 3 sampling seeds for diffusion) | Mean max reward | Success (95% CI) |
| ------------------------------------------- | -----------: | ---------------: |
| Random / linear (MSE) | 0.13 / 0.12 | 0% (0–4%) |
| MLP (MSE) | 0.53 | 2% (1–7%) |
| MLP + chunking (MSE) | 0.64 | 13% (8–21%) |
| Diffusion, paper defaults (`dp`) | 0.92 | 50% (45–56%) |
| **Diffusion, tuned (`dp_final`)** | **0.96** | **83% (78–87%)** |

The 83% pools 300 episodes (77%, 85% and 86% for the three sampling seeds). Chunking alone takes the MLP from 2% to 13%, but the same inputs and outputs trained as a diffusion model reach
50% even with untuned defaults, so most of the gain comes from the generative objective. The 83% reproduces in
a fresh process, gives 80% on 200 further unseen seeds, and 78% when 50 episodes run one at a time instead of in
a batch (ruling out a bug in our batched evaluator). Because it is one training run, we retrained `dp_final` with three new seeds and repeated its protocol
(checkpoint chosen on dev). The new models score 82.0%, 76.3% and 78.3% on test, so `dp_final` reaches
79.8 ± 3.0% (mean ± sd) over four runs. Sampling alone moves a model a lot: one of them scores 68% with one
sampling seed and 84% with another on the same 100 starts. We take about 80% as our result. Chi et al. (2023) report 0.95 (best checkpoint) for
their CNN policy on keypoints against our 0.96, although normalization and evaluation differ.

## 4. What mattered

**Validation loss does not pick good checkpoints.** Our first notebook kept the lowest-validation-loss
checkpoint, which Brian noticed was always near epoch 42, so longer training never changed the model. For the
`dp` run (500 epochs, Ta = 8), validation loss is lowest at epoch 41 while dev success climbs from 34% at
epoch 50 to 69% at epoch 200 and then declines (Figure 1, left). For the 284K U-Net, the best-validation checkpoint gets 23% on held-out seeds and the
final weights 56%, despite 25% higher loss. Brian's runs of the 284K U-Net on fresh seeds agree (42% for the best-validation checkpoint, 58% for the
final weights after 500 epochs).

Success is a threshold event and the loss is continuous, but that cannot be the whole explanation, since
accuracy in logistic regression is also a threshold on a continuous score and validation loss still tracks it
well. We think the main difference is that our policy runs in closed loop. In supervised learning, test inputs
come from the same distribution as validation inputs and a prediction does not change the next input. Here
every action moves the block, so small errors push the policy into states the demonstrations never visit,
where errors compound. This is the covariate-shift problem of behavior cloning (Ross et al., 2011), and
validation loss is computed only on human states. Two secondary effects probably add to this. The loss
averages over all 100 noise levels and all frames, while 16-step DDIM uses only a few noise levels and only a
few frames near the final alignment decide success. And for a generative policy, a denoiser that fits the
training actions more tightly (higher validation loss) may commit to one demonstrated way of pushing instead of
blending several; we have not tested this. The MLP shows the same mismatch (below), so the closed-loop
explanation seems to apply to regression too.

We now choose checkpoints by dev success. For `dp_final` it was flat at 78–83% between epochs 100 and 225, so
training well past the loss minimum matters more than the exact epoch. Stopping near epoch 175 instead of 500
and Ta = 4 instead of 8 are the two changes that take `dp` (50%) to `dp_final` (83%).

![Left: validation loss (grey) and dev success (blue) of the 16.6M U-Net over 500 epochs; the dotted line is the validation-loss minimum. Right: held-out success of three 284K U-Net checkpoints against their validation loss. Lower loss does not mean higher success.](figures/val_loss_vs_success.png){width=80%}

**How many actions to execute before replanning.** On the final weights of `dp`, success follows an inverted U in Ta (Figure 2):
49% at Ta = 1, 57.5% at 2, 61% at 4, then 51% at 8 and 47% at 15 (dev seeds). Going from Ta = 1 to 2 gains 8.5 points and 2 to 4 another 3.5 (within noise), and since the
policy is queried up to 300 / Ta times per episode, Ta = 4 also needs a quarter of the network calls of
Ta = 1. Long commitments still bring the
block close (mean max reward peaks later, at Ta = 8) but miss the final alignment, which needs frequent small
corrections. Replanning every step may let consecutive plans pick different modes and make the pusher jitter, but we
did not measure this. The right Ta depends on the model: the chunked MLP peaks at 8, and the 284K U-Net with 100 DDIM steps does
best at Ta = 1 (70%) and gets steadily worse as Ta grows (Brian's run of it: 58% at Ta = 1, 28% at Ta = 8).
We suspect that a model whose samples are consistent from step to step can afford to replan every step,
while one that switches modes more often needs a few committed steps. Ta should be tuned per model rather than
copied from the paper.

![Dev success against the number of actions executed before replanning (Ta) for the 16.6M U-Net, the chunked MLP and the 284K U-Net.](figures/action_horizon.png){width=52%}

**Other tuning results** (notebook sections 4–7). With the 16.6M model, anything from 4 to 32 DDIM steps gives
similar success (50–60% on 50 dev episodes, ±14 points), 2 steps fails completely, and 100-step DDPM reaches
64% but is about 7x slower per decision. The 284K U-Net is much more sensitive (45% at 25 DDIM steps, 2% at
10). EMA versus raw weights made no measurable difference for `dp` (51% vs. 54% on 200 dev episodes). Giving the single-step MLP 2 or 4 past observations cut validation MSE by
more than 4x but did not help in the simulator (mean max reward 0.48, 0.37 and 0.49 for 1, 2 and 4 frames, 3 seeds
each, against 0.50 for a same-size control that repeats the current frame 4 times). We think the MLP learns
to continue the demonstrator's recent motion, which works on held-out demonstrations but in closed loop means
continuing its own mistakes. Oversampling the last 25% of
each demonstration 3x, an idea from Dash's notebook, helped the 284K U-Net in both comparisons (28% → 42% at 80 epochs on dev, 52% → 56% at 300 on held-out
seeds), but within single-run noise. Brian trained a 16.7M U-Net, about `dp_final`'s size, with the 284K implementation's recipe, and it matched
the 284K U-Net (58%, 44–71%, on 50 fresh seeds), at about three times the compute. Since `dp_final` is almost the
same size and reaches 80–83%, its recipe (lr 1e-4 with a cosine schedule and warmup, relative actions) and
Ta = 4 seem to matter more than capacity, although 50 episodes can only rule out large effects.

**Architecture ablations with three training seeds.** Following the feedback on our draft, we retrained each
ablation of `dp_250` with 3 training seeds. `dp_250` is `dp_final`'s architecture and settings, trained on
90% of the demonstrations and evaluated at its final epoch, which is why it scores below `dp_final` (whose own
final epoch scored 72.5% on dev). The training seeds change the
initialization, batch order and validation split. All models see the same 200 dev starts, so we compare them
start by start and count, out of 600 pairs (3 seeds × 200 starts), the starts that only one model solves
(paired 95% interval, exact McNemar test; Figure 3).

| Change from `dp_250` | Params | 3 seeds, mean ± sd | Only ref. / only this | Ref. − this, pts (95% CI) | p |
| --------------------- | -----: | --------------: | ---------: | ---------------------: | -----: |
| none (reference) | 16.6M | 68.3 ± 3.8% | | | |
| 1 observation frame | 16.4M | 64.3 ± 8.5% | 132 / 108 | +4.0 (−1.1, 9.1) | 0.14 |
| smaller U-Net (64/128/256 ch.) | 4.5M | 69.0 ± 4.6% | 119 / 123 | −0.7 (−5.7, 4.4) | 0.85 |
| absolute actions | 16.6M | 63.5 ± 2.2% | 140 / 111 | +4.8 (−0.3, 10.0) | 0.08 |

Relative actions probably help a little (absolute actions score lower for two of three seeds and by 4.8 points
overall). They shrink the action range from the whole 512-pixel workspace to a few tens of pixels around the
pusher, which should help most in the final alignment. The 3.6x smaller U-Net matches the reference despite
having the lowest validation loss, and it is not more stable across seeds.
Training seed matters as much as these choices: the 1-frame model ranges from 54.5% to 69.5%, and one of its
seeds alone is 17.5 points worse than the reference (p < 0.001) while the other two are slightly better, so a
single run would have produced a false "significant" result. Pairing helped less than expected. Two different models disagree on 40–42% of the starts, but a reference
model evaluated twice with different sampling seeds already disagrees with itself on 35–38% (orange row in
Figure 3b). For about a third of the starts success is close to a coin flip, which pairing cannot remove.
The pooled 600-pair intervals are also somewhat optimistic, because the same 200 starts are reused for every
training seed.

![(a) Success over 3 training seeds: bars are means, dots are seeds, error bars one sd. (b) Reference minus each ablation over 600 paired starts, with 95% intervals; the orange row compares each reference model with itself under another sampling seed.](figures/multiseed.png){width=76%}

\newpage

## 5. How the policy fails

We bucket each episode by its best coverage: success (> 95%), near miss (85–95%), partial (50–85%) or far
(< 50%). Peak coverage of a failed episode is 0.95 × its max reward, so the table needs no re-running.

| Policy (test seeds) | Success | Near miss | Partial | Far | Near-miss share of failures |
| ------------------------ | ------: | ------: | ------: | ------: | ------: |
| MLP (MSE) | 2% | 29% | 20% | 49% | 30% |
| MLP + chunking (MSE) | 13% | 34% | 15% | 38% | 39% |
| Diffusion, paper defaults | 50% | 41% | 2% | 7% | 83% |
| Diffusion, tuned | 83% | 12% | 1% | 4% | 71% |

About half of the MLP's episodes never get above 50% coverage, while the diffusion policies almost always get
the T most of the way in. Tuning mainly turned near misses into successes (41% → 12% of episodes), while the
far rate barely moved. We then re-ran `dp_final` on the test seeds with per-step coverage recorded (Figure 4). It reproduces the headline exactly
(248 of 300), and its 52 failures split into 37 near misses, 4 partial and 11 far. A typical near miss reaches 85–94% by step 100–150 and then makes small corrections in that band until the
episode ends. Failed episodes reach their best coverage at a median of step 198, and only 8 of the 52 are still
improving in their last 30 steps, so they are stuck rather than slow. The far episodes mostly plateau early, as
if the policy found no plan that makes progress from those starts.

![Goal coverage over time for the 52 failed test episodes of `dp_final`, by failure type; the dashed line is the 95% success threshold.](figures/dp_final_failure_traces.png){width=52%}

### 5.1 Planning more finely near the goal (James; replication by Kaiqi)

If most failures happen during final alignment, the policy could plan more carefully only there.
`PrecisionPolicy` wraps `dp_final` and, once the T covers enough of the goal, switches to finer planning: a
smaller Ta, more denoising steps, or both. Coverage is computed from the 8 observed keypoints and the fixed
goal pose, and matches the simulator's own value to within 1e-6, so the policy uses no extra information.
Nothing is retrained. On the dev seeds nine settings (switching at 80, 85 or 90% coverage to Ta = 1, Ta = 2,
or Ta = 1 with 100-step DDPM) all scored 79–84% against 81.5% for `dp_final`, inside the ±5.4-point noise of
200 episodes. We kept the best, Ta = 1 from 80% coverage, knowing that the best of nine is flattered. Both
versions then ran on the same held-out layouts with the same sampling seed, on a Colab T4. "Fixed" counts
episodes only the precision version solved, "broken" those only `dp_final` solved; intervals resample whole
layouts, and p is an exact McNemar test.

| Held-out set | Episodes | `dp_final` | +precision | Diff. (95% CI) | Fixed/broken | p |
| -------------- | --------: | ----------: | -----------: | -----------------: | -------------: | ------: |
| test, 3 runs | 300 | 77.7% | 81.0% | +3.3 (−2.7, 9.7) | 45/35 | 0.31 |
| fresh | 200 | 78.0% | 84.5% | +6.5 (−0.5, 13.5) | 32/19 | 0.09 |
| unused | 500 | 79.8% | 81.8% | +2.0 (−2.4, 6.4) | 67/57 | 0.42 |
| **all** | **1000** | **78.8%** | **82.1%** | **+3.3 (0.1, 6.5)** | **144/111** | **0.045** |

On this checkpoint the gain is modest: about one failure in six. The first 500 episodes suggested +4.6 points,
and the 500 unused layouts run afterwards to check it gave +2.0. Near misses fell from 165 to 135 while
partial and far failures barely changed, and evaluation took twice as long, since the policy replans every
step after 80% coverage. On the T4, `dp_final` scored 77.7% on the test seeds instead of 83% with the same
checkpoint; we think small floating-point differences change the diffusion samples and compound over an
episode. Both versions ran on the same GPU, so the comparison is fair.

To check whether the gain holds for other training runs, we repeated the test comparison on the three
retrained `dp_final` models from Section 3 (900 paired episodes over the same 100 layouts), adding the setting
the grid left out: 100-step DDPM from 80% coverage with Ta unchanged.

| Precision setting | `dp_final` | +precision | Diff. (95% CI) | Fixed/broken | p |
| --------------------------- | ---------: | -----------: | -----------------: | -------------: | ------: |
| Ta = 1 | 78.9% | 79.7% | +0.8 (−2.7, 4.1) | 132/125 | 0.71 |
| 100-step DDPM, Ta = 4 | 78.9% | 75.6% | −3.3 (−7.1, 0.4) | 123/153 | 0.08 |

With Ta = 1 the gain shrinks to +0.8 points, no single model gains more than 2.3, and near misses barely move
(167 → 158). More denoising steps alone does not help and, if anything, adds near misses (167 → 190). The
gain on the original checkpoint did not replicate, so it is at most small, and more careful sampling from the
same model does not seem to fix the near misses.

## 6. Limitations

Most of Section 4 compares single training runs, because one 16.6M model took about 36 minutes on our laptops
and Colab. A desktop GPU in the last week let us run the seed studies above, which showed that training and
sampling noise are as large as many effects we report. Results also depend on the GPU: the same checkpoint
scored 83% on one machine and 77.7% on a Colab T4. Keypoints remove perception, so our numbers are not
comparable to image-based results. Next we would evaluate with many more starts and sampling seeds, and test
whether diffusion's advantage really comes from committing to one mode, by measuring how often consecutive plans
switch sides of the block.

## 7. Contributions

- **Kaiqi Wang**: merged the baseline code into one package with a shared evaluation path (PR #1). Wrote
  an independent diffusion-policy implementation with batched lockstep evaluation and tests. Ran the
  checkpoint-selection, execution-horizon, sampler-steps, late-weighting, and training-seed experiments
  on separate dev and held-out seed sets. Ran the observation-history MLP ablation with a same-size
  control, and wrote the near-miss failure analysis. Ported both into `src/pusht_dp` (presets, `failures.py`,
  per-step coverage in `evaluate()`, tests). For the final version, ran the three-seed ablation study (12 models) with start-by-start paired comparisons and the sampling-noise control
  (`pusht_dp/stats.py`, `scripts/multiseed.sh`), retrained `dp_final` with three new seeds to put an interval
  on the headline and to re-test the precision phase (`scripts/final_seeds.sh`), and revised the report to address the instructor's feedback.
  Wrote the results notebook and this report.
- **Kaylee Kirkelie**: set up the project scaffolding (uv environment, dataset loading, observation/action
  windowing, normalization, tests) and the 2D two-cluster toy comparing DDPM with MSE regression. Built the
  main pipeline in `src/pusht_dp/`: the FiLM-conditioned 1D U-Net with relative actions, cosine-schedule
  DDPM/DDIM samplers, and the batched lockstep simulator evaluator. Ran the tuning experiments on dev seeds
  (training length, execution horizon, EMA, sampler steps) that produced the final `dp_final` model, its
  held-out test evaluation (83%), and the re-check on 200 fresh seeds (80%).
- **Brian Chen**: wrote the first baselines in `pusht/`: the single-step MLP (and the observation that its
  validation MSE bottoms out early while simulator reward keeps improving), a linear-regression baseline,
  and the 2D toy diffusion experiments. Found and fixed the out-of-bounds action bug in simulator
  evaluation: gym-pusht does not clip actions, so far-away targets let the pusher pass through walls.
  Noticed that our early training script silently reloaded the lowest-validation-loss checkpoint (epoch 42),
  so the extra epochs were never used, which started the investigation in Section 4. Re-evaluated the candidate
  models on 50 fresh seeds with 95% confidence intervals, and ran the model-size comparison (Section 4) and an
  execution-horizon check (Ta = 1 vs. Ta = 8 on the 284K U-Net).
- **Dash Riley**: wrote the literature review for the proposal and midterm report, set up the midterm
  report outline, and organized the group meetings. Built an early end-to-end diffusion-policy notebook
  in which he introduced the late-step weighting studied in Section 4 and reached about 70% success. Noticed that
  our max rewards were already close to the paper's while success lagged, and suggested that the policy was
  failing in the last few moves, which is the question Section 5 answers. Wrote the related work section and
  the comparison with Chi et al. in this report.
- **James Baek**: worked on the project proposal. Implemented a precision final phase (`src/pusht_dp/precision.py`): once the T covers enough of the goal, the policy switches to finer
  planning (smaller Ta and/or more denoising steps), with coverage computed from the observed keypoints.
  To support this he reworked `evaluate()` to keep a per-environment action queue, so environments in one
  batch can plan different numbers of actions; trajectories for existing policies are unchanged. Tuned
  it on dev seeds, compared it with `dp_final` on 1,000 held-out episodes (adding 500 unused layouts to check
  the first result), and wrote the first version of Section 5.1 and its notebook section.

## References

Chi et al. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion.* RSS 2023. \
Florence et al. *Implicit Behavioral Cloning.* CoRL 2021. \
Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. \
Nichol, Dhariwal. *Improved Denoising Diffusion Probabilistic Models.* ICML 2021. \
Perez et al. *FiLM: Visual Reasoning with a General Conditioning Layer.* AAAI 2018. \
Ross, Gordon, Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning.* AISTATS 2011. \
Song, Meng, Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021.
