# Diffusion Policy on Push-T from keypoints

EE 344 final project. Brian Chen, Dash Riley, James Baek, Kaiqi Wang, Kaylee Kirkelie

Code, notebook and raw results: <https://github.com/kkirke/push-t>. Every number in this report comes from
`notebooks/results.ipynb`, which reads the files in `results/` and has the full tables and figures for the
experiments we only summarize here.

## Abstract

We train a diffusion policy (Chi et al., 2023) on Push-T, an object manipulation task from robotics, using
keypoint observations. The keypoints are a handcrafted state representation read directly from the simulator,
so the policy does not have to learn perception from images. On 100 held-out test episodes our tuned policy
reaches 83% success and 0.96 mean max reward, and on another 200 unseen episodes it reaches 80%. Over four
training runs it averages 80 ± 3% on the test episodes. The best
mean-squared-error (MSE) baseline trained on the same 206 human demonstrations, an MLP that also predicts action chunks, reaches 13%.
Our main findings come from tuning:

1. Validation loss is a poor signal for choosing a checkpoint. It bottoms out around epoch 40–50, while
   simulator success keeps rising until roughly epoch 175–200. Three of us found this independently, in two
   separate codebases.
2. For our main model, success follows an inverted U in the number of actions executed before replanning,
   from 49% when replanning every step to 61% at 4 steps and back to about 50%. Mean max reward peaks later,
   at 8 steps. Smaller models do best when they replan every step.
3. The remaining failures are mostly near misses, where the T is almost in place but the last few percent
   of alignment never happens. Planning more finely once the T is nearly in place recovered some of them for
   our final model (+3.3 points over 1,000 held-out episodes), but not for three retrained copies of it (+0.8).
4. Retraining with 3 seeds moves success by up to 15 points, and the same model succeeds or fails on a third
   of the starts depending only on the sampling seed. With this much noise, none of our architecture
   ablations is significant.

## 1. Introduction

In Push-T (Florence et al., 2021), a circular pusher has to slide a T-shaped block onto a fixed T-shaped
target. The demonstrations are multimodal. When the block needs to rotate, a person might push on either side
of it, and both choices work. A policy trained with mean squared error averages them, which can mean pushing
the middle of the block or hesitating between plans. A diffusion policy learns the whole action distribution
and samples from it, so it can commit to one mode at a time (Chi et al., 2023).

We reimplemented this idea at a smaller scale, with keypoints instead of images, to see how much the
generative objective helps over regression on the same data and which design choices matter for closed-loop
success. Most of our time went into the second question, because our first diffusion models were far from the
paper's numbers and the obvious metrics did not tell us why.

## 2. Related work

Florence et al. (2021) introduced Push-T together with Implicit Behavioral Cloning, which uses energy-based
models to represent multiple valid actions. Our model builds on Denoising Diffusion Probabilistic Models (Ho
et al., 2020), where a network learns to predict the Gaussian noise added to data under a fixed schedule and
samples are drawn by reversing the process. We use the cosine schedule of Nichol and Dhariwal (2021). Because
the time to generate an action limits how fast a robot can respond, we sample with DDIM (Song et al., 2021),
which needs fewer denoising iterations and no retraining.

The policy follows Chi et al. (2023). It predicts 16 actions at a time from a short history of observations
but replans after every four, so each burst follows one plan while the policy still reacts to what happens.
This is the receding-horizon idea from model predictive control (MPC): plan over a long horizon, execute only
the first few actions, then replan from the state that actually results. The network is their temporal U-Net,
conditioned on the observations and the diffusion timestep through FiLM (Perez et al., 2018). Unlike Chi et
al., we only study state observations, on a much smaller compute budget, and we report success rate next to
mean max reward to separate finishing the task from getting close.

## 3. Setup

We use `lerobot/pusht_keypoints`, with 206 human demonstrations and 25,650 frames at 10 Hz. An observation has
18 numbers, the pusher's (x, y) position and the (x, y) positions of 8 keypoints on the T block. These
keypoints are a handcrafted feature that the simulator reports exactly, so our setting removes the perception
problem of the image-based task. An action is the (x, y) target the pusher is driven toward. Validation splits
are by episode.

We evaluate in `gym-pusht` (`obs_type="environment_state_agent_pos"`). Each step's reward is the fraction of
the target covered by the block, divided by 0.95 and clipped to 1. An episode is a success once coverage
exceeds 95%, and episodes are capped at 300 steps. We report the paper's mean max reward (best reward per
episode, averaged) and also success rate, because an episode stuck at 90% coverage scores 0.95 without
finishing the task.

Each simulator seed fixes one starting configuration. Our early numbers came from only 10 seeds, with ±30
points of uncertainty, so we later separated seeds by purpose. All tuning for the main pipeline
(`src/pusht_dp`) used dev seeds 200000–200199. The headline table uses test seeds 100000–100099, touched once
at the end, and the final model was re-checked once on 300000–300199. The precision phase in Section 7.1 reused these
two sets and added 500 layouts (500000–500499) that nothing else touched. Kaiqi's side experiments (`pusht/`, PR
#1) used 300000–300099 as dev and 400000–400099 as held-out seeds. Intervals are 95% Wilson intervals.
Diffusion results pool 3 sampling seeds over the same 100 starts, which makes their intervals a bit
optimistic.

## 4. Methods

All learned policies in `src/pusht_dp` share the data pipeline and min-max normalization to [−1, 1], and the
chunked ones share receding-horizon execution. The MSE baselines are a
linear layer and an MLP (3 hidden layers of 256 units) that map the current observation to the next action,
and a chunked MLP that sees the last 2 observations, predicts the next 16 actions relative to the pusher and
executes 8. The chunked MLP has the diffusion policy's inputs and outputs with a regression loss, so it
separates the effect of chunking from that of the diffusion objective.

The diffusion policy is a conditional 1D U-Net over time with channels (128, 256, 512) and 16.6M parameters,
with FiLM conditioning in every residual block. It learns to predict the noise added to a 16-step action chunk
(cosine schedule, K = 100) and is sampled with 16-step DDIM, clipping the predicted clean actions to the
training range. It sees To = 2 observations, predicts Tp = 16 actions relative to the pusher, executes the
first Ta and replans. We train with AdamW (lr 1e-4, weight decay 1e-6, 500 warm-up steps, cosine decay) and
evaluate an exponential moving average (EMA) of the weights. `dp` uses the paper's defaults (Ta = 8, 500
epochs). `dp_final` uses Ta = 4, 250 epochs and all 206 demonstrations. We saved a checkpoint every 25 epochs
and picked epoch 175 by success on the dev seeds.

Kaiqi also wrote an independent implementation in `pusht/` (PR #1) with a 284K-parameter U-Net (about 60x
smaller), To = 3, z-score normalization, Adam at a fixed learning rate of 1e-3 and 100-step DDIM. It is weaker (58% on its held-out seeds, against about 80%
for `dp_final`), but it lets us check which findings hold across very different models.

## 5. Results

![Success rate of each policy on the 100 test seeds, with 95% Wilson intervals.](figures/headline.png)

| Policy | Mean max reward | Success | 95% CI |
| --- | ---: | ---: | --- |
| Random | 0.13 | 0% | 0–4% |
| Linear (MSE) | 0.12 | 0% | 0–4% |
| MLP (MSE) | 0.53 | 2% | 1–7% |
| MLP + chunking (MSE) | 0.64 | 13% | 8–21% |
| Diffusion, paper defaults (`dp`) | 0.92 | 50% | 45–56% |
| **Diffusion, tuned (`dp_final`)** | **0.96** | **83%** | **78–87%** |

*Test seeds 100000–100099. Diffusion pools 3 sampling seeds (77%, 85%, 86% for `dp_final`).*

Chunking alone does not close the gap. It takes the MLP from 2% to 13%, but the same inputs and outputs
trained as a diffusion model reach 50% even with untuned defaults, so most of the improvement comes from the
generative objective. Many MLP episodes stay near zero reward because the pusher drifts or stalls, while the
diffusion policies reach a max reward near 1.0 in almost every episode (notebook, section 1).

The 83% held up when we checked it. It reproduces exactly in a fresh process, the 200 seeds
300000–300199 give 80%, and running 50 test episodes one at a time instead of in a batch, to rule out a batching bug, gives 78%. It is, however, a single training run. We retrained `dp_final` with three new training seeds on
another GPU and repeated its protocol, choosing the checkpoint on the dev seeds (epochs 150, 175 and 125). On
the test seeds the new models score 82.0%, 76.3% and 78.3% (3 sampling seeds each, against 81%, 79% and 82.5% at the selected
epochs on dev), so over all four runs `dp_final` reaches 79.8 ± 3.0% (mean ± sd). Sampling alone moves one model a lot: one of them scores 68% with one sampling seed and 84% with
another on the same 100 starts. We take about 80% as our result. Table 1 of Chi et al. (2023) reports 0.95 at the best checkpoint and 0.91 averaged over
the last 10 checkpoints for their CNN diffusion policy on keypoints, against our 0.96 mean max reward and
82.7% success (3 × 100 test episodes) after much shorter training. Reward normalization, checkpoint selection
and evaluation differ, so this only suggests comparable performance.

## 6. What actually mattered

### 6.1 Validation loss does not pick good checkpoints

The group's first notebook kept the checkpoint with the lowest validation loss. Brian noticed that this was
always around epoch 42, so training for 80, 200 or 500 epochs had returned essentially the same model. Once we
stopped doing that, three of us saw the same pattern in separate runs.

![Left: validation loss (grey) and dev success (blue) of the 16.6M U-Net over 500 epochs; the dotted line marks the lowest validation loss (epoch 41). Right: held-out success of three checkpoints of the 284K U-Net plotted against their validation loss, with 95% intervals. In both panels, lower validation loss does not mean higher success.](figures/val_loss_vs_success.png)

For the 16.6M model, validation loss is lowest at epoch 41 and then rises, while dev success climbs from 34%
at epoch 50 to 69% at epoch 200 before slowly declining. For the 284K model, the lowest-validation-loss
checkpoint (epoch 53) gets 23% on held-out seeds and the final EMA weights after 300 epochs get 56%, with
about 25% higher validation loss. Brian's runs on seeds 300000–300049 agree (42% for the best-validation
checkpoint, 58% for the final EMA weights after 500 epochs).

Success is a threshold event (coverage above 95%) and the loss is continuous, but that cannot be the whole
explanation, since accuracy in logistic regression is also a threshold on a continuous score and validation
loss still tracks it well. We think the main difference is that our policy runs in closed loop. In supervised
learning, test inputs come from the same distribution as validation inputs and a prediction does not change
the next input. Here every action moves the block, so small errors push the policy into states the
demonstrations never visit, where errors compound. This is the covariate-shift problem of behavior cloning
(Ross et al., 2011). Validation loss is computed only on human states and never sees the states the policy
actually reaches.

Two secondary effects probably add to this. First, the loss averages over all 100 noise levels and all
frames. Sampling with 16-step DDIM uses only a few of those noise levels, and only a few frames near the final
alignment decide whether coverage crosses 95%. Getting better on those can flip episodes to success while the
average gets slightly worse. Second, rising validation loss usually signals overfitting, but for a generative policy a denoiser that
fits the training actions more tightly may produce samples that commit to one demonstrated way of pushing
instead of blending several. We have not tested this last idea. The MLP shows the same mismatch (Section 6.3),
so the closed-loop explanation seems to apply to regression too.

We now choose checkpoints by success on dev seeds. For `dp_final`, success was flat at about 78–83% between
epochs 100 and 225, so training well past the validation-loss minimum at epoch 41 matters much more than picking exactly epoch 175.

### 6.2 How many actions to execute before replanning

![Success on dev seeds against the number of actions executed before replanning (Ta), for the 16.6M U-Net with 16 DDIM steps, the chunked MLP, and the 284K U-Net with 100 DDIM steps.](figures/action_horizon.png)

For the 16.6M model, Ta = 4 is best (61% on dev, against 51% at the paper's Ta = 8 and 49% at Ta = 1), so
`dp_final` uses it. The curve is an inverted U with clear diminishing returns. Going from Ta = 1 to 2 gains
8.5 points, 2 to 4 gains another 3.5 (within noise), and beyond 4 success drops to 51% at 8, 52% at 12 and 47%
at 15. Since the policy is queried up to 300 / Ta times per episode, Ta = 4 also needs a quarter of the network
calls of Ta = 1. Mean max reward peaks later than success, at Ta = 8 (0.95 versus 0.94 at Ta = 4). Long
commitments still bring the block close, but they lose the final alignment, which needs frequent small
corrections (Section 7). Replanning more often lets the policy react to where the block actually is, but
consecutive plans can pick different modes and make the pusher jitter.

Other models behave differently. The chunked MLP peaks at Ta = 8, while the 284K U-Net with 100 DDIM steps
does best at Ta = 1 (70%) and gets steadily worse as Ta grows, and so does Brian's run of the same 284K U-Net (58% at Ta = 1,
28% at Ta = 8). We suspect that a model whose samples are consistent from step to step can afford to replan
every step, while one that switches modes more often needs a few committed steps, but we have not tested this.
Ta should be tuned per model rather than copied from the paper.

### 6.3 Other tuning results

These experiments are covered in sections 4–7 of the notebook, so we only give the main numbers.

With the 16.6M model, anything from 4 to 32 DDIM steps gives similar success (50–60% on 50 dev episodes), 2
steps fails completely, and 100-step DDPM reaches 64% but is about 7x slower per decision than 16-step DDIM. With 50 episodes each point
is uncertain by about ±14 points, so these differences are within noise. The 284K U-Net is much more sensitive
to the number of DDIM steps (45% at 25 steps, 2% at 10). EMA versus raw weights made no measurable difference
for `dp` (51% vs. 54% on 200 dev episodes).

Giving the single-step MLP its last 2 or 4 observations (3 training seeds each) cut validation MSE from 0.0046
to 0.0010 but did not help in the simulator. On the dev seeds, mean max reward was 0.48 ± 0.03 with one frame,
0.37 ± 0.02 with two (worse for every training seed) and 0.49 ± 0.01 with four, the same as a same-size control
that repeats the current observation 4 times (0.50 ± 0.04). No variant reached 10% success. Our reading is that the MLP learns to continue the demonstrator's recent motion,
which works on held-out demonstrations but in closed loop means continuing its own mistakes.

Since most failures happen during final alignment, we also tried sampling the last 25% of every demonstration
3x as often in training, following an idea from Dash's notebook. With the 284K U-Net it helped in every
comparison (28% → 42% at 80 epochs on dev seeds, 52% → 56% at 300 epochs on held-out seeds), but these are
single training runs with intervals of about ±10 points, so we cannot claim a reliable effect.

Finally, Brian checked whether the 284K U-Net was simply too small. A 16.7M FiLM-conditioned U-Net, about 60
times larger and trained with the same late-step weighting, reached 58% (44–71%) on 50 fresh seeds
(300000–300049, unseen by his training and selection), exactly what the 284K U-Net reached there, at about three times the compute. Since
`dp_final` is almost the same size and reaches 80–83%, the training recipe (lr 1e-4 with a cosine schedule and
warmup, relative actions) and Ta = 4 at test time seem to matter more than capacity on keypoints, although 50
episodes (about ±13 points) can only rule out large effects.

### 6.4 Architecture ablations with three training seeds

Each model changes one design choice relative to `dp_250`, the main U-Net (2 observation frames, relative
actions, Ta = 4) trained for 250 epochs on the 90% training split and evaluated with its final EMA weights on
the 200 dev seeds. Kaylee's first pass, one training run per setting (the "First pass" column below, separate from the three
new seeds), found no difference larger than its interval. We then retrained every setting with 3 training seeds (12 models); the seed changes the initialization, the batch order and which 10% of demonstrations is held out.
Since all models see the same 200 starts, we compare them start by start, counting the starts only one model
solves, and put a paired 95% interval on the difference (`pusht_dp/stats.py`).

| Change from `dp_250` | Params | Val loss | First pass | 3 seeds, mean ± sd | Only ref. / only this | Ref. minus this (95% CI) | McNemar p |
| ---------------------- | ------: | -------: | ------: | ------------: | ------: | ---------------------------: | ---------: |
| none (reference) | 16.6M | 0.047 | 72% | 68.3 ± 3.8% | | | |
| 1 observation frame | 16.4M | 0.050 | 70% | 64.3 ± 8.5% | 132 / 108 | +4.0 (−1.1 to +9.1) | 0.14 |
| 4.5M U-Net | 4.5M | 0.035 | 68% | 69.0 ± 4.6% | 119 / 123 | −0.7 (−5.7 to +4.4) | 0.85 |
| absolute actions | 16.6M | 0.074\* | 67% | 63.5 ± 2.2% | 140 / 111 | +4.8 (−0.3 to +10.0) | 0.08 |

*4.5M U-Net: channels 64/128/256 instead of 128/256/512. "Only ref. / only this" counts the starts, out of 600
pairs (3 training seeds × 200 starts), that only one of the two models solves. Paired differences are in points.*

\* *Not comparable, since absolute actions are normalized over the whole 512-pixel workspace.*

![(a) Success of each setting over 3 training seeds: bars are means, dots are individual seeds, error bars are one standard deviation. (b) Reference minus each ablation, paired over the same 200 starts for each of the 3 training seeds (600 pairs), with 95% intervals. The orange row compares each reference model with itself under a different sampling seed.](figures/multiseed.png)

Absolute actions are lower for two of the three training seeds and by 4.8 points overall (p = 0.08), so
relative actions probably help a little. Relative actions shrink the action range from the whole
workspace to a few tens of pixels around the pusher, which should help most in the final alignment. The 1-frame result is weaker than its average suggests: its
+4.0 points come from one training seed, and the other two seeds slightly favor a single frame. The 3.6×
smaller U-Net matches the reference (−0.7 points) despite having the lowest validation loss of the comparable
models, and it is not more stable across training seeds (sd 4.6 vs. 3.8 points).

Training seed matters as much as these design choices. The 1-frame model ranges from 54.5% to 69.5%, and its
seed-1 run alone is 17.5 points worse than the matching reference (p < 0.001) while its other two seeds are
slightly better. One unlucky run would have given us a "significant" result. The pooled 600-pair intervals are also somewhat
optimistic, because the same 200 starts are reused for every training seed.

Pairing helped less than we expected. Two different models disagree on 40–42% of the starts, but a reference
model evaluated twice with different sampling seeds already disagrees with itself on 35–38% of starts
(orange row in Figure 4b). For about a third of the starts, success is close to a coin flip for a given model, and pairing
cannot remove that. Narrower intervals would need more starts or several sampling seeds per start, in addition
to more training seeds.

The first-pass `dp_250` run (72%; 68.3% over the three new seeds) is 11 points below `dp_final` (83% on test, 83% at its selected epoch on dev). In `dp_final`'s
own selection curve the last epoch scored 72.5% and epoch 175 scored 83%, so checkpoint selection, not the
extra 10% of demonstrations, explains most of that gap.

## 7. How the policy fails

We sort each episode by the best coverage it reaches: success (> 95%), near miss (85–95%), partial (50–85%) or
far (< 50%). For a failed episode, peak coverage is exactly 0.95 × its max reward, so we can bucket the test
episodes from Section 5 without re-running anything (`src/pusht_dp/failures.py`).

| Policy | Success | Near miss | Partial | Far | Near misses as a share of failures |
| -------------------------- | -------: | -------: | -------: | -------: | --------------------: |
| MLP (MSE) | 2% | 29% | 20% | 49% | 30% |
| MLP + chunking (MSE) | 13% | 34% | 15% | 38% | 39% |
| Diffusion, paper defaults | 50% | 41% | 2% | 7% | 83% |
| Diffusion, tuned | 83% | 12% | 1% | 4% | 71% |

About half of the MLP's episodes never get above 50% coverage, while the diffusion policies almost always get
the T most of the way in. Tuning (`dp` → `dp_final`) mainly turned near misses into successes (41% → 12% of
episodes), while the far rate barely moved. The 284K U-Net shows the same pattern (near misses fell from 22
to 10–13 out of 50 with longer training, far stayed at 2–4).

To see how near misses happen, we re-ran `dp_final` on the test seeds with per-step coverage recorded
(`run_experiments.py failures`). The rerun reproduces the headline exactly, 248 of 300 episodes (83%), and its
52 failures split into 37 near misses, 4 partial and 11 far.

![Goal coverage over time for the 52 failed test episodes of the tuned policy, colored by failure type; the dashed line is the 95% success threshold.](figures/dp_final_failure_traces.png)

A typical near miss reaches 85–94% coverage, often by step 100–150, and then spends the rest of the episode
making small corrections in that band without crossing 95%. Failed episodes reach their best coverage at a
median of step 198, and only 8 of the 52 are still improving in their last 30 steps, so most are stuck rather
than slow. The 11 episodes in the far bucket mostly plateau early, as if the policy found no plan that makes progress from
those starts. Diffusion usually picks a workable way to push the block, and most of the remaining failures come from small
alignment errors just below the 95% threshold.

### 7.1 Planning more finely near the goal (James; replication by Kaiqi)

If most failures happen during final alignment, the policy could plan more carefully only there.
`PrecisionPolicy` (`src/pusht_dp/precision.py`) wraps `dp_final` and, once the T covers enough of the goal,
switches to finer planning: a smaller Ta, more denoising steps, or both. Below the threshold it runs exactly
like `dp_final`. Coverage is computed from the 8 observed keypoints and the fixed goal pose, and matches the
simulator's own value to within 1e-6, so the policy uses no extra information. Nothing is retrained.

On the dev seeds we tried nine settings: switching at 80%, 85% or 90% coverage, to Ta = 1, Ta = 2, or Ta = 1
with 100-step DDPM. All scored between 79% and 84%, against 81.5% for `dp_final`, well inside the ±5.4-point
interval of 200 episodes (Figure 6, left). We kept the best one, Ta = 1 from 80% coverage, knowing that the
best of nine looks better than it is. We then compared it with `dp_final` on held-out layouts with the same
sampling seed, start by start. "Fixed" counts episodes only the precision version solved, "broken" those only
`dp_final` solved. The held-out sets are the test seeds (100 layouts, 3 sampling seeds), the fresh seeds
300000–300199 and the unused seeds 500000–500499, 800 layouts in all. Differences are in points, and the
interval resamples whole layouts, because the three test runs share their 100 layouts.

| Held-out set | Episodes | `dp_final` | +precision | Diff. (95% CI) | Fixed/broken | p |
| -------------- | --------: | ----------: | -----------: | -----------------: | -------------: | ------: |
| test, 3 runs | 300 | 77.7% | 81.0% | +3.3 (−2.7, 9.7) | 45/35 | 0.31 |
| fresh | 200 | 78.0% | 84.5% | +6.5 (−0.5, 13.5) | 32/19 | 0.09 |
| unused | 500 | 79.8% | 81.8% | +2.0 (−2.4, 6.4) | 67/57 | 0.42 |
| **all** | **1000** | **78.8%** | **82.1%** | **+3.3 (0.1, 6.5)** | **144/111** | **0.045** |

![Left: the nine precision settings on the 200 dev seeds, with 95% intervals; the dashed line is `dp_final` without switching. Right: `dp_final` and the precision phase on each held-out run, on the same layouts.](figures/precision.png)

For this checkpoint the gain is modest: +3.3 points, or about one failure in six (21.2% → 17.9%). The first 500 held-out
episodes suggested +4.6 points, and the 500 unused layouts we ran afterward to check that gave +2.0, so part
of the first estimate was luck. The phase helps where it was aimed: near misses fell from 165 to 135, while
partial (9 → 8) and far (38 → 36) failures barely moved, since it only acts once the T is mostly in place. It
also doubles evaluation time (527 s vs. 262 s), because the policy replans every step after 80% coverage.

These runs used a Colab T4, where `dp_final` scored 77.7% on the test seeds instead of the 83% in Section 5,
with the same checkpoint and seeds. Our best guess is that small floating-point differences change the
diffusion samples and then compound over an episode, but we did not confirm it. Both versions ran on the same
GPU, so the comparison is fair, but its absolute numbers should not be compared with Section 5.

To check whether the gain holds for other training runs, we repeated the test comparison on the three
retrained `dp_final` models from Section 5 (900 paired episodes over the same 100 layouts, same interval
method). We also added the setting the grid left out, 100-step DDPM from 80% coverage with Ta unchanged.

| Precision setting | `dp_final` | +precision | Diff. (95% CI) | Fixed/broken | p |
| --------------------------- | ---------: | -----------: | -----------------: | -------------: | ------: |
| Ta = 1 | 78.9% | 79.7% | +0.8 (−2.7, 4.1) | 132/125 | 0.71 |
| 100-step DDPM, Ta = 4 | 78.9% | 75.6% | −3.3 (−7.1, 0.4) | 123/153 | 0.08 |

With Ta = 1 the gain shrinks to +0.8 points, no single model gains more than 2.3, and near misses barely move
(167 → 158). More denoising steps alone does not help and, if anything, adds near misses (167 → 190). So the
+3.3 points on the original checkpoint do not carry over to other training runs. Replanning more often near
the goal helps at most a little, and the near misses seem to need more than more careful sampling from the
same model.

## 8. Limitations and next steps

Our biggest limitation is the number of training seeds, and the bottleneck was compute. Until the last week we
trained on laptop GPUs and Colab, where one 16.6M model took about 36 minutes plus several more for
evaluation, so three seeds of every setting would have taken a full day of one person's machine. Most of
Section 6 therefore compares single training runs, even though training seed alone moved the small 284K model
between 56% and 60% on held-out seeds and the large U-Nets by up to 15 points (Section 6.4), as much as many
of the effects we report. For the final report we had access to a faster desktop GPU, which trained the 12 models
of Section 6.4 in about 1.5 hours, and three more runs of `dp_final` (Section 5) in about 40 minutes.

Sampling adds its own noise, since a third of the dev starts succeed or fail depending only on the sampling
seed, and even the GPU matters: the same checkpoint and seeds gave 83% in Section 5 and 77.7% on a Colab T4
(7.1), so we only compare numbers from the same machine. Finally, because keypoints remove the perception
problem, our numbers are not comparable to the paper's image-based results.

If we continued, we would first evaluate every model with several sampling seeds on many more starts, since
sampling noise now limits most of our comparisons. Then we would measure how often consecutive plans switch
sides of the block, to test the paper's claim that diffusion handles multimodality better.

## 9. Contributions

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
  so the extra epochs were never used, which started the investigation in 6.1. Re-evaluated the candidate
  models on 50 fresh seeds with 95% confidence intervals, and ran the model-size comparison (6.3) and an
  execution-horizon check (Ta = 1 vs. Ta = 8 on the 284K U-Net).
- **Dash Riley**: wrote the literature review for the proposal and midterm report, set up the midterm
  report outline, and organized the group meetings. Built an early end-to-end diffusion-policy notebook
  in which he introduced the late-step weighting studied in 6.3 and reached about 70% success. Noticed that
  our max rewards were already close to the paper's while success lagged, and suggested that the policy was
  failing in the last few moves, which is the question Section 7 answers. Wrote the related work section and
  the comparison with Chi et al. in this report.
- **James Baek**: worked on the project proposal. Implemented a precision final phase (`src/pusht_dp/precision.py`): once the T covers enough of the goal, the policy switches to finer
  planning (smaller Ta and/or more denoising steps), with coverage computed from the observed keypoints.
  To support this he reworked `evaluate()` to keep a per-environment action queue, so environments in one
  batch can plan different numbers of actions; trajectories for existing policies are unchanged. Tuned
  it on dev seeds, compared it with `dp_final` on 1,000 held-out episodes (adding 500 unused layouts to check
  the first result), and wrote Section 7.1 and its notebook section.

## Reproducing

```sh
uv sync
uv run jupyter nbconvert --to notebook --execute notebooks/results.ipynb   # all tables and figures, ~10 s
```

Training and evaluation commands for the main pipeline are in the top-level `README.md`. The
observation-history ablation, the failure analysis and the three-seed ablations can be rerun with:

```sh
for p in mlp_single mlp_h2 mlp_h4 mlp_repeat4; do
  uv run python scripts/train.py $p
  for s in 1 2; do uv run python scripts/train.py $p --seed $s --name ${p}_s$s; done
done
uv run python scripts/run_experiments.py history_mlp failures
scripts/multiseed.sh    # Section 6.4: 12 trainings + evaluation
scripts/final_seeds.sh  # Sections 5 and 7.1: dp_final with 3 new training seeds
uv run python scripts/run_experiments.py sampling_noise
uv run python scripts/run_experiments.py precision precision_final precision_extra   # 7.1, needs checkpoints/dp_final/best.pt
```

The precision results were run on Colab with `notebooks/colab_precision.ipynb`.

The small-U-Net results in `results/kaiqi/` come from Kaiqi's earlier `pusht/` code (PR #1, commit `750eb65`):
`python -m pusht.diffusion_policy train|eval` and `python -m pusht.near_miss`.

## References

- Chi, C., Feng, S., Du, Y., Xu, Z., Cousineau, E., Burchfiel, B., and Song, S. *Diffusion Policy: Visuomotor
  Policy Learning via Action Diffusion.* RSS 2023.
- Florence, P., et al. *Implicit Behavioral Cloning.* CoRL 2021.
- Ho, J., Jain, A., and Abbeel, P. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
- Nichol, A., and Dhariwal, P. *Improved Denoising Diffusion Probabilistic Models.* ICML 2021.
- Perez, E., Strub, F., de Vries, H., Dumoulin, V., and Courville, A. *FiLM: Visual Reasoning with a General
  Conditioning Layer.* AAAI 2018.
- Ross, S., Gordon, G., and Bagnell, D. *A Reduction of Imitation Learning and Structured Prediction to
  No-Regret Online Learning.* AISTATS 2011.
- Song, J., Meng, C., and Ermon, S. *Denoising Diffusion Implicit Models.* ICLR 2021.
