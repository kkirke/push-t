# Diffusion Policy on Push-T from keypoints

EE 344 final project, draft. Brian Chen, Dash Riley, James Baek, Kaiqi Wang, Kaylee Kirkelie

Code, notebook and raw results: <https://github.com/kkirke/push-t>. Every number in this report comes from
`notebooks/results.ipynb`, which reads the files in `results/`.

## Abstract

We train a diffusion policy (Chi et al., 2023) to solve Push-T from low-dimensional keypoint
observations. We compare it with regression baselines trained on the same 206 human demonstrations.
On 100 held-out test episodes, our tuned diffusion policy reaches **83% success** and **0.96 mean max
reward**. The best MSE baseline, an MLP that also predicts action chunks, reaches 13%. On another 200
unseen seeds the tuned policy reaches 80%. Our main findings come from the tuning process:

1. Validation loss is a poor signal for choosing a checkpoint. It bottoms out around epoch 40–50,
   while simulator success keeps rising until roughly epoch 175–200. Three of us found this
   independently, in two separate codebases.
2. The number of actions executed before replanning matters, and the best value depends on the
   model and sampler.
3. The remaining failures are mostly near misses. The policy gets the T almost into place and then
   cannot finish the last few percent of alignment. Switching to finer planning once the T is nearly
   in place recovers some of them: +3.3 points over 1,000 held-out episodes (95% CI +0.1 to +6.5).

## 1. Introduction

Push-T is a 2D manipulation task. A circular pusher has to slide a T-shaped block until it covers
a fixed T-shaped target. The task looks simple, but the demonstrations are multimodal: when the
block needs to rotate, a human might push on either side of it, and both choices are fine. A policy
trained with mean squared error learns the average of these choices, which is often an action
nobody would actually take, such as pushing the middle of the block or hesitating between two
plans. Diffusion policies instead learn the whole distribution of actions and sample from it, so
they can commit to one mode at a time. That is the main reason Chi et al. introduced them, and
Push-T is one of their benchmarks.

Our goal was to reimplement this idea at a smaller scale and with keypoint observations instead of
images. We wanted to find out (a) how much the generative objective helps compared with regression
on exactly the same data, and (b) which design choices actually matter for closed-loop success.
Most of our effort went into (b), because the first diffusion models we trained were far from
the paper's numbers and the obvious metrics did not tell us why.

## 2. Related work

One of the main motivations for using diffusion models in this project is their ability to capture multimodal distributions. In the Push-T task, there are multiple actions that are valid for most given states. For example, the model may choose to approach the T from the left or right and achieve the same final position. A typical regression model would have a hard time with this because it would use MSE and average out two valid choices, resulting in a poor decision. Florence et al. (2021) addressed this problem with Implicit Behavioral Cloning, which uses energy-based models to represent multiple valid actions. The Push-T task itself comes from their work.

The foundation of our model comes from Ho et al. (2020), who introduced Denoising Diffusion Probabilistic Models. During training, Gaussian noise is added to data using a predefined noise schedule, and a NN is trained to predict the added noise given the noisy data and the diffusion timestep. During inference, this process is reversed, and the model generates samples using the underlying distribution. Nichol and Dhariwal (2021) expanded on this work by introducing a cosine noise schedule, which we use in our final implementation.

One limitation of DDPMs is the computational cost. Song et al. (2021) addressed this by using Denoising Diffusion Implicit Models, which allows samples to be generated using fewer denoising iterations without forcing the model to be retrained. This is very helpful in robotics, because the time required to generate an action affects the ability of the agent to respond to changes. Our final implementation uses 100 diffusion timesteps during training, but only 16 denoising steps during inference, reducing the computational cost of generating action sequences.

Rather than predicting individual actions, we followed ideas from Diffusion Policy: Visuomotor Policy Learning via Action Diffusion, Chi et al. (2023). Our diffusion policy predicts sequences of actions conditioned on a history of observations. This approach allows the model to choose a direction, and provides a balance between maintaining consistent movements and responding to environment changes. Although the model predicts 16 actions at a time, it replans after every four, so each four-step burst follows a plan while the policy still reacts to what happens.

Our architecture also draws from the temporal U-Net in Chi et al. (2023), which uses FiLM (Perez et al., 2018). FiLM allows conditioning information to influence intermediate network features using learned scaling and shifting operations. This allows our implementation to have the observation history and diffusion timestep both influence the generation of actions based on the current state of the agent and T-block.

Chi et al. (2023) covers both image-based and state-based diffusion policies, but our project only focuses on Push-T using numerical observations. We also worked with a smaller computational budget, which led to us exploring changes in training duration, execution horizon, and sampling strategies, and their effect on the performance. We also report success rate along with mean maximum reward to better understand how often the model fully completes the task as opposed to just getting close to the goal.

## 3. Setup

**Data.** We use `lerobot/pusht_keypoints`, which has 206 human demonstrations and 25,650 frames at
10 Hz. An observation has 18 numbers: the pusher's (x, y) position and the (x, y) positions of 8
keypoints on the T block. An action is the (x, y) target that the pusher is driven toward. When we
need a validation set, we split by episode rather than by frame, so that frames from the same
demonstration never appear on both sides of the split.

**Simulator and metric.** We evaluate in `gym-pusht` with `obs_type="environment_state_agent_pos"`,
which returns the same 18 numbers. Each step's reward is the fraction of the target the block
covers, divided by 0.95 and clipped to 1. An episode counts as a **success** once coverage exceeds
95%, and episodes are capped at 300 steps. Following the paper, we report **mean max reward**, the
best reward in each episode averaged over episodes. We also report **success rate**, because
max reward hides a lot: an episode that gets stuck at 90% coverage scores 0.95 but never
finishes the task.

**Seeds.** Every simulator seed sets one starting configuration. Early on, we reported numbers
from 10 seeds, and the ±30-point uncertainty made it hard to tell real improvements from noise.
After that, we kept separate seed sets for tuning and for final results:

| Seeds | Used for |
| --- | --- |
| 200000–200199 | dev: every tuning decision for the main pipeline (`src/pusht_dp`) |
| 100000–100099 | test: the headline table, touched once at the end |
| 300000–300199 | a second unseen set, used once to re-check the final model, and in the precision comparison (7.1) |
| 300000–300099, 400000–400099 | dev and held-out sets for Kaiqi's side experiments (`pusht/`, PR #1) |
| 500000–500499 | unused layouts, added to check the precision comparison (7.1) |

Intervals are 95% Wilson intervals over episodes. Diffusion results pool 3 sampling seeds over the
same 100 starts. These pooled intervals are a bit optimistic, because the three runs share starting
configurations.

## 4. Methods

All learned policies share the same data pipeline, the same normalization, and the same receding-horizon
execution. The only thing that changes between them is the training objective.

**Baselines (MSE regression).**
- *Linear*: a single linear layer from the current observation to the next action.
- *MLP*: 3 hidden layers of 256 units. It takes the current observation and outputs the next action.
- *MLP + chunking*: the same MLP, but it sees the last 2 observations and predicts the next 16 actions
  relative to the pusher's position, then executes 8 of them. In other words, this is the diffusion policy's
  input/output setup with a regression loss. It separates the effect of chunking from the effect of
  the diffusion objective.

**Diffusion policy.** The network is a conditional 1D U-Net over time, as in Chi et al.: down-sampling
channels (128, 256, 512) and 16.6M parameters. The observation history and the diffusion step are
injected through FiLM in every residual block. We train it to predict the noise added to a
16-step action chunk, with a cosine schedule over K = 100 diffusion steps. At inference time, we start
from Gaussian noise and denoise with DDIM in 16 steps, clipping the predicted clean actions to the
range of the training data at each step. The policy sees the last To = 2 observations, predicts
Tp = 16 actions relative to the current pusher position, executes the first Ta of them, and then
replans. We train with AdamW (lr 1e-4, weight decay 1e-6, 500 warm-up steps, cosine decay) and keep an
exponential moving average (EMA) of the weights, which is what we evaluate.

- `dp`: the paper's defaults, Ta = 8, 500 epochs.
- `dp_final`: the tuned model. It uses Ta = 4, 250 epochs, and all 206 demonstrations (no validation split).
  We save a checkpoint every 25 epochs and pick one by success on the **dev** seeds. Epoch 175 won.

**A second, smaller implementation.** Kaiqi built an independent version in `pusht/` (PR #1), starting
from the group's Colab notebook. It uses a 284K-parameter temporal U-Net (about 60x smaller), To = 3,
z-score normalization, Adam at lr 1e-3, EMA decay 0.995, and 100-step DDIM. It is clearly the weaker
model: 58% success on its held-out seeds, versus about 80% for `dp_final`. It is useful here because
it lets us check which findings hold across very different models.

## 5. Results

![headline](figures/headline.png)

| Policy | Mean max reward | Success | 95% CI |
| --- | ---: | ---: | --- |
| Random | 0.13 | 0% | 0–4% |
| Linear (MSE) | 0.12 | 0% | 0–4% |
| MLP (MSE) | 0.53 | 2% | 1–7% |
| MLP + chunking (MSE) | 0.64 | 13% | 8–21% |
| Diffusion, paper defaults (`dp`) | 0.92 | 50% | 45–56% |
| **Diffusion, tuned (`dp_final`)** | **0.96** | **83%** | **78–87%** |

*Test seeds 100000–100099. Diffusion pools 3 sampling seeds (77%, 85%, 86% for `dp_final`).*

The gap between regression and diffusion is large, and chunking alone does not close it. Going from
the single-step MLP to the chunked MLP raises success from 2% to 13%, but the same input/output
setup trained as a diffusion model reaches 50% even with the untuned defaults. Most of the improvement
therefore comes from the generative objective, not from predicting chunks.

The distribution of max reward per episode shows what this looks like:

![max reward distribution](figures/max_reward_distribution.png)

The MLP baselines are spread across the whole range. Many of their episodes stay near zero, because
the pusher drifts or stalls instead of committing to one way of pushing. The diffusion policies put
almost all of their episodes in the top bin.

**Is 83% real?** We checked it in three ways. The test numbers reproduce exactly when re-run in a
fresh process. On 200 more seeds (300000–300199) that were never used for anything else, the
result is 80%. Evaluating 50 test episodes one at a time instead of batched gives 78%. We think
**80–83%** is the honest number to report.

In table 1 of Chi et al. (2023), the CNN-based diffusion policy using keypoint (state) observations achieved a best-checkpoint score of 0.95 and an average score of 0.91 across the last 10 checkpoints. Our final implementation achieved mean maximum reward of 0.96 and an average success rate of 82.7% on the test seeds (`dp_final`, 3 × 100 episodes). This suggests that we were able to have a comparable performance despite having a much shorter training period. However, differences in reward normalization, checkpoint selection, and evaluation methods bar us from making any direct comparisons to the paper's model.

## 6. What actually mattered

### 6.1 Validation loss does not pick good checkpoints

This finding changed our results the most. The group's first notebook kept the checkpoint with the
lowest validation loss. Brian noticed that this checkpoint was always around epoch 42, so training
for 80, 200, or 500 epochs had returned essentially the same model. Once we stopped doing that, all three of us
saw the same pattern in separate runs:

![validation loss vs success](figures/val_loss_vs_success.png)

On the left, for the 16.6M model, validation loss is lowest at epoch 41 and then rises steadily.
Over the same period, dev success climbs from 34% at epoch 50 to 69% at epoch 200, then slowly
declines. On the right, for the 284K model, the lowest-validation-loss checkpoint (epoch 53) gets 23%
on held-out seeds, while the final EMA weights after 300 epochs get 56%, even though their validation
loss is about 25% higher. Brian's runs on seeds 300000–300049 agree: the best-validation checkpoint
got 42%, and the final EMA weights after 500 epochs got 58%.

We think this happens because validation loss measures something different from what we care about.
The validation loss is the average noise-prediction error over all diffusion steps and all frames of
held-out demonstrations. A model can keep getting sharper at the few low-noise steps and the few
precise frames that decide whether the T actually lands, while getting slightly worse on average.
Validation loss also never sees the policy's own mistakes, because it is computed on human states,
not on the states the policy drives itself into. The same mismatch shows up for the MLP (Section 6.4),
where lower validation error came with worse simulator reward.

In practice, we choose checkpoints by **simulator success on dev seeds**. For `dp_final`, success was
flat at about 78–83% between epochs 100 and 225 (see the notebook), so the exact choice of epoch 175
matters less than not stopping at epoch 40.

### 6.2 How many actions to execute before replanning

![action horizon](figures/action_horizon.png)

For the 16.6M model with 16 DDIM steps, Ta = 4 is best (61% on dev, versus 51% at the paper's Ta = 8
and 49% at Ta = 1). That result is why `dp_final` uses Ta = 4. The chunked MLP peaks at Ta = 8. The small
284K model with 100 DDIM steps behaves differently: it does best when it replans every step
(Ta = 1, 70%) and gets steadily worse as Ta grows. Brian's small model shows the same, 58% at Ta = 1
and 28% at Ta = 8.

Replanning more often lets the policy react to where the block actually is. The cost is that
consecutive plans can choose different modes and make the pusher jitter. Our guess is that a model
whose samples are more consistent from one step to the next can afford to replan every step, while a
model that switches modes more often needs a few committed steps. We have not tested this directly,
so we only report it as a hypothesis. The practical lesson is that Ta should be tuned for each model,
not copied from the paper.

### 6.3 Denoising steps, sampler, and EMA

![sampler steps](figures/sampler_steps.png)

For the 16.6M model, anything from 4 to 32 DDIM steps gives similar success (50–60% on 50 dev episodes).
At 2 steps it fails completely. 100-step DDPM is slightly better (64%) but about 7x slower per decision than 16-step DDIM.
These are 50-episode estimates, so each point has an uncertainty of about ±14 points. The small model
is much more sensitive: it needs about 100 steps, gets 45% at 25 steps, and gets 2% at 10 steps. One
likely reason is that it clips predicted actions to the workspace in z-score units, which is much looser
than the [−1, 1] clip in the main pipeline, so early denoising steps with few iterations can go far off.
We have not confirmed this.

EMA weights versus raw weights made no measurable difference for `dp` (51% vs. 54% on 200 dev episodes).

### 6.4 More observation history fits better but does not play better (Kaiqi)

A natural first idea for helping the MLP is to give it more context. We fed the single-step MLP the last
1, 2, or 4 observations, and in every case it still predicted only the current action. As a control, we
also gave it the current observation repeated 4 times. That control has exactly the same network size as
the 4-frame model but contains no additional information. Each variant was trained with 3 seeds and
evaluated on the 200 dev seeds (`mlp_h2`, `mlp_h4`, `mlp_repeat4` presets;
`run_experiments.py history_mlp`).

![history MLP](figures/history_mlp.png)

| Input | Validation MSE | Mean max reward (range over 3 training seeds) | Success |
| --- | ---: | ---: | ---: |
| current observation | 0.0046 | 0.48 (0.45–0.50) | 5.8% |
| last 2 observations | 0.0010 | 0.37 (0.36–0.39) | 1.7% |
| last 4 observations | 0.0010 | 0.50 (0.49–0.50) | 5.2% |
| current observation ×4 (control) | 0.0044 | 0.50 (0.47–0.55) | 6.5% |

History made the MLP fit the demonstrations much better: validation error fell by more than 4x with
either 2 or 4 frames. That better fit did not carry over to the simulator. Two frames made the policy
worse for every training seed (0.37 vs. 0.48 mean max reward). Four frames came out level with the
single frame and with the same-size control. The repeated-frame control scores the same as the single
frame, so the extra input width by itself does not matter.

An earlier version of this experiment, in the `pusht/` code from PR #1 (z-score inputs, Adam without a
learning-rate schedule, 50 seeds), found the same 4x drop in validation error. There, history hurt for
both 2 and 4 frames (0.38 → 0.22 and 0.17). The 4-frame result therefore depends on training details,
but the overall conclusion holds in both pipelines: lower validation error does not mean a better
policy. This is the same mismatch as in Section 6.1, shown in a model simple enough to check with three
training seeds in a few minutes.

One plausible reading is that with history the MLP learns to continue the demonstrator's recent motion.
That is almost always right on held-out demonstrations, but in closed loop the "recent motion" is the
policy's own, mistakes included. We have not tested this directly.

### 6.5 Oversampling the end of demonstrations (Kaiqi)

Since most failures happen during final alignment (Section 7), we tried sampling the last 25% of every
demonstration 3x as often during training ("late3x"). Dash first tried this kind of late-step weighting in
his notebook. With the small model it was better at every
comparison we ran: 28% → 42% at 80 epochs (dev seeds), and 52% → 56% at 300 epochs (held-out seeds). However, every
comparison used a single training seed, and the intervals are about ±10 points. We therefore cannot claim
a reliable effect. An earlier comparison that suggested 20% → 40% used only 10 seeds (2 vs. 4 successes).

### 6.6 Model size (Brian)

Brian tested whether the small model was simply too small. He trained a larger FiLM-conditioned U-Net
(16.7M parameters, about 60 times the 284K small U-Net) with the same late-step weighting and evaluated it on
50 fresh seeds (300000–300049). It reached **58% (44–71%)**, exactly what the small model reached on the same
seeds when trained for 500 epochs and run with its final EMA weights (58%). The large model cost about three
times as much compute and gained nothing. Its validation noise-prediction loss also started rising early,
which looked like overfitting. As 6.1 shows, though, a rising validation loss on its own does not mean
worse rollouts, so we do not read too much into that.

Size is clearly not the whole story. `dp_final` has almost the same size (16.6M) and reaches 80–83%, and in
6.7 a 4.5M version of that U-Net trained with the same settings loses only about 4 points. What differs between
Brian's run and `dp_final` is the training setup: learning rate 1e-4 with a cosine schedule and warmup, relative
actions, and Ta = 4 at test time. Our conclusion is that capacity stops being the bottleneck somewhere below a
few million parameters on keypoint observations, and that the training recipe and the execution horizon matter
more. One caveat: with 50 episodes the intervals are about ±13 points, so this comparison can only rule out
large effects.

### 6.7 Architecture and representation ablations (Kaylee)

Each model changes one design choice relative to `dp_250`: the main U-Net (16.6M parameters, 2 observation
frames, actions relative to the pusher) trained for 250 epochs on the 90% training split, run with Ta = 4 and 16
DDIM steps. Every model uses its final epoch-250 EMA weights and is evaluated on the 200 dev seeds, with one
training seed each.

![ablations](figures/ablations.png)

| Change from `dp_250` | Params | Final val loss | Mean max reward | Success (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| none (reference) | 16.6M | 0.047 | 0.94 | 72% (65–78%) |
| 1 observation frame instead of 2 | 16.4M | 0.050 | 0.95 | 70% (63–76%) |
| small U-Net (channels 64/128/256 instead of 128/256/512) | 4.5M | 0.035 | 0.93 | 68% (61–74%) |
| absolute actions instead of relative | 16.6M | 0.074\* | 0.93 | 67% (60–73%) |

\* Not comparable: absolute actions are normalized over the whole 512-pixel workspace, so the noise-prediction
loss is measured in a different space.

None of these changes moves success by more than the noise. All four intervals overlap heavily, and the
training-seed spread reported in Section 8 (up to 10 points for the small model) is as large as these
differences. Three points are still useful:

- **The second observation frame is not what makes the policy work.** With keypoints, one frame already shows
  where the block is. Velocity information from a second frame adds at most a few points. This matches the MLP
  result in 6.4, where history did not help either.
- **Relative actions are the most helpful of the three choices, but not by a significant margin.** Switching to
  absolute pixel targets costs ~5 points (72% → 67%) and is the lowest of the four. Relative actions shrink the
  action range from the whole workspace to a few tens of pixels around the pusher, so the same normalized
  error means a smaller error in pixels. That should matter most in the final alignment, where failures
  happen. One training seed cannot confirm it.
- **A 3.6× smaller U-Net loses only ~4 points**, even though it has the *lowest* validation loss of the comparable models.
  This is the same pattern as 6.1: validation loss does not rank policies. It also supports the note in 6.6
  that training settings, not size, explain the gap between the small and large models.

`dp_250` (72%) is also 11 points below `dp_final` (83% on test, 83% at its selected epoch on dev). The only
differences are the extra 10% of demonstrations and picking the checkpoint by dev-seed success instead of
taking the last epoch. In `dp_final`'s own selection curve, the last epoch scored 72% and the selected epoch
175 scored 83%. So checkpoint selection, not the extra data, accounts for most of that gap.

## 7. How the policy fails

We sort each episode by the best coverage it ever reaches: success (> 95%), near miss (85–95%),
partial (50–85%), or far (< 50%). For a failed episode, peak coverage is exactly 0.95 × its max reward,
so we can bucket all of the test episodes from Section 5 without re-running anything
(`src/pusht_dp/failures.py`).

![failure buckets](figures/failure_buckets.png)

| Policy | Success | Near miss | Partial | Far | Near misses as a share of failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP (MSE) | 2% | 29% | 20% | 49% | 30% |
| MLP + chunking (MSE) | 13% | 34% | 15% | 38% | 39% |
| Diffusion, paper defaults | 50% | 41% | 2% | 7% | 83% |
| Diffusion, tuned | 83% | 12% | 1% | 4% | 71% |

The two kinds of model fail in different ways. The regression baselines often never get close: about
half of the MLP's episodes end below 50% coverage. The diffusion policies almost always get the T most of
the way in, and their failures are mostly near misses. Tuning (`dp` → `dp_final`) mainly turned near
misses into successes (41% → 12% of episodes); the "far" rate barely moved. The small U-Net from PR #1
behaves the same way on its own dev seeds: training longer cut near misses from 22 to 10–13 out of 50,
while "far" stayed at 2–4.

To see *how* near misses happen, we need coverage over time. `evaluate()` records it, and
`run_experiments.py failures` re-ran `dp_final` on the test seeds (3 sampling seeds × 100 episodes) to collect
the traces. It reproduces the headline exactly: 248 of 300 episodes succeed (83%). Of the 52 failures, 37 are
near misses, 4 partial and 11 far.

![dp_final failure traces](figures/dp_final_failure_traces.png)

The coverage traces show what goes wrong. A typical near miss reaches 85–94% coverage, often by step
100–150, then spends the rest of the episode making small corrections in that band without crossing 95%.
Failed episodes reach their best coverage at a median of step 198. Only 8 of the 52 failures are still
improving in their last 30 steps, so running out of time is not the main problem: most are stuck, not slow.
In 7 failures a correction pushes the block back out, losing more than 0.2 coverage after the peak. The 11
"far" episodes mostly plateau early at low coverage, which suggests the policy found no plan that makes
progress from those starts. Successful episodes take a median of 175 of their 300 steps. The small U-Net
from PR #1 looks the same, except that about a third of its failures are still improving at the end
(its plot: `figures/near_miss_traces.png`).

So the hard part is not finding the right pushing strategy, which diffusion already handles. It is
the last few millimeters of alignment, where small errors in the action matter most.

### 7.1 Targeting the near misses: a precision final phase (James)

If most failures happen during final alignment, the policy could plan more carefully only there.
`PrecisionPolicy` (`src/pusht_dp/precision.py`) wraps `dp_final`. In every episode whose current coverage is
at or above a threshold, it plans with finer settings: a smaller Ta, more denoising steps, or both. Below the
threshold it runs exactly as before, and it switches back if a correction pushes coverage below the threshold
again. Coverage is computed from the observation itself: the 8 keypoints are the corners of the T's two
rectangles and the goal pose is fixed, so the policy uses no information it does not already have. This
computed coverage matches the simulator's own value to within 1e-6. No retraining is involved.

**Tuning on dev seeds.** We tried switching at 80%, 85% or 90% coverage, combined with three precision
settings: Ta = 1, Ta = 2, and Ta = 1 with 100-step DDPM. All nine scored between 79% and 84% on the 200 dev
seeds, against 81.5% for `dp_final`, well inside the ±5.4-point interval of a 200-episode estimate (left
panel below). We kept the best, switching to Ta = 1 at 80% coverage (84% on dev), knowing that picking the
best of nine flatters it.

![precision final phase](figures/precision.png)

**Held-out comparison.** Both versions ran on the same layouts with the same sampling seed, so episodes are
compared in pairs. The p-value is an exact two-sided McNemar test on the episodes that only one version
solved. The interval resamples whole starting layouts, so the three test runs on the same 100 layouts are
not counted as independent.

| Held-out set | Episodes (layouts) | `dp_final` | + precision | Difference, points (95% CI) | Fixed / broken | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| test, 3 sampling seeds | 300 (100) | 77.7% | 81.0% | +3.3 (−2.7 to +9.7) | 45 / 35 | 0.31 |
| fresh, 300000–300199 | 200 (200) | 78.0% | 84.5% | +6.5 (−0.5 to +13.5) | 32 / 19 | 0.09 |
| unused, 500000–500499 | 500 (500) | 79.8% | 81.8% | +2.0 (−2.4 to +6.4) | 67 / 57 | 0.42 |
| **all** | **1000 (800)** | **78.8%** | **82.1%** | **+3.3 (+0.1 to +6.5)** | **144 / 111** | **0.045** |

The precision phase helps, but modestly: +3.3 points, which removes about one failure in six (21.2% → 17.9%).
The first 500 held-out episodes suggested +4.6 points. The 500 unused layouts, run afterwards to check that
result, gave +2.0, so part of the first estimate was luck. Pooled over 800 layouts, the interval's lower end
is just above zero.

It helps where it was aimed. Across all 1,000 episodes, near misses fell from 165 to 135, while partial
(9 → 8) and far (38 → 36) failures barely changed. Precision mode only acts once the T is mostly in place,
so it cannot rescue episodes that never get close.

It costs compute: over all held-out runs, evaluation took 2.0× as long (527 s vs. 262 s), because the policy
replans every step once coverage passes 80%.

Two caveats:

- **These runs used a different GPU.** They ran on a Colab T4. There, `dp_final` scores 77.7% on the test
  seeds, against 83% in Section 5 with the same checkpoint and seeds, and its mean episode lengths differ
  too, so the episodes really play out differently. Our best explanation is that small floating-point
  differences change the diffusion samples and then compound over the episode, but we have not confirmed
  this. Both versions in this section ran on the same GPU, so the comparison is fair, but its absolute
  numbers should not be compared with Section 5's.
- **The grid did not try more denoising steps without changing Ta.** Every setting replans more often (Ta =
  1 or 2), so we cannot tell whether a more precise plan alone would help.

## 8. Limitations and next steps

- **One training run per setting.** Except for the 3 training seeds of the small model, every ablation
  compares single training runs. Training seed alone moved the small model between 56% and 60% on
  held-out seeds and between 64% and 74% on the 50-seed set, which is as large as some of the effects
  we report.
- **Ablations are single runs on dev seeds.** The Section 6.7 ablations (1 observation frame, small U-Net,
  absolute actions) each use one training seed and the final-epoch weights. None differs from the reference
  by more than its confidence interval. Separating effects of a few points would need several training
  seeds per setting.
- **Keypoints, not images.** Keypoint observations remove the perception problem, so our numbers are not
  comparable to the paper's image-based results.
- **Results depend on the GPU.** The same checkpoint and seeds gave 83% on the GPU behind Section 5 and
  77.7% on a Colab T4 (7.1). Comparisons within one run are fair, but numbers from different GPUs should
  not be mixed.
- **Next experiments,** in order of expected value: (1) a few training seeds of `dp_final` to put an
  interval on the headline; (2) the precision phase (7.1) on the GPU used for Section 5, plus more denoising
  steps without changing Ta, which our grid left out; (3) checking the paper's claim that diffusion handles
  multimodality better, by measuring how often consecutive plans switch sides of the block.

## 9. Contributions

- **Kaiqi Wang**: merged the baseline code into one package with a shared evaluation path (PR #1). Wrote
  an independent diffusion-policy implementation with batched lockstep evaluation and tests. Ran the
  checkpoint-selection, execution-horizon, sampler-steps, late-weighting, and training-seed experiments
  on separate dev and held-out seed sets. Ran the observation-history MLP ablation with a same-size
  control, and wrote the near-miss failure analysis. Ported both into `src/pusht_dp` (presets, `failures.py`,
  per-step coverage in `evaluate()`, tests). Wrote the results notebook and this report draft.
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
  models on 50 fresh seeds with 95% confidence intervals, and ran the model-size comparison (6.6) and an
  execution-horizon check (Ta = 1 vs. Ta = 8 on the small model).
- **Dash Riley**: wrote the literature review for the proposal and midterm report, set up the midterm
  report outline, and organized the group meetings. Built an early end-to-end diffusion-policy notebook
  in which he introduced the late-step weighting studied in 6.5 and reached about 70% success. Noticed that
  our max rewards were already close to the paper's while success lagged, and suggested that the policy was
  failing in the last few moves, which is the question Section 7 answers. Wrote the related work section and
  the comparison with Chi et al. in this report.
- **James Baek**: worked on the project proposal. Implemented a precision final phase (`src/pusht_dp/precision.py`,
  on branch `james/precision-phase`): once the T covers enough of the goal, the policy switches to finer
  planning (smaller Ta and/or more denoising steps), with coverage computed from the observed keypoints.
  To support this he reworked `evaluate()` to keep a per-environment action queue, so environments in one
  batch can plan different numbers of actions; trajectories for existing policies are unchanged. Tuned it
  on dev seeds and compared it with `dp_final` on 1,000 held-out episodes, adding 500 unused seeds to check
  the first result (Section 7.1). Ran these experiments on Colab and wrote Section 7.1 and its notebook section.

## Reproducing

```sh
uv sync
uv run jupyter nbconvert --to notebook --execute notebooks/results.ipynb   # all tables and figures, ~10 s
```

Training and evaluation commands for the main pipeline are in the top-level `README.md`. The
observation-history ablation and the failure analysis are part of it:

```sh
for p in mlp_single mlp_h2 mlp_h4 mlp_repeat4; do
  uv run python scripts/train.py $p
  for s in 1 2; do uv run python scripts/train.py $p --seed $s --name ${p}_s$s; done
done
uv run python scripts/run_experiments.py history_mlp failures
```

The precision-phase results (7.1) need the `dp_final` checkpoint at `checkpoints/dp_final/best.pt`. They
were run on a Colab GPU with `notebooks/colab_precision.ipynb`, which runs:

```sh
uv run python scripts/run_experiments.py precision precision_final precision_extra
```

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
- Song, J., Meng, C., and Ermon, S. *Denoising Diffusion Implicit Models.* ICLR 2021.
