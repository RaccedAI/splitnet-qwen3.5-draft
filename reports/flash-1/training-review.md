# Training review of run flash-1, before the next pilot

Written 2026-11-27 from the raw files of `runs/flash-1`, the training code as it ran, and five literature notes
(`research_notes/Draft model training review/`). It answers one question: why the fine-tune moved tokens per pass by
1.4% when G3 (a) wants 10%, and what to change before trying again. Every figure that is not in
[`report.md`](report.md) was computed for this review; section 7 says how. Figures from papers come from the notes,
which were read through automated page readers: spot-check a number before quoting it outside. The NVIDIA recipe and
three papers the argument leans on were read a second time, independently.

## The short version

The fine-tune did what its loss asked. On text it had not seen, the tuned draft is 9% closer to the target in KL and
10% closer in total variation. The gate did not see it, for three reasons that the next pilot can change.

1. **The gate scores the draft's top token; the loss trains its whole distribution.** Rules G and A read only the
   draft's argmax. On ordinary text the fine-tune lowered total variation by 7 to 8% and KL by 2%, and moved the top
   token at under 1 position in 100. It sharpened the draft more than it taught it new tokens: the draft's own
   confidence went from calibrated (error 0.7%) to overconfident (2.6%). Under rules B and C, which read the
   distribution, the same checkpoint gains 3.6 to 4.0% on the default sampler and 8.2 to 9.3% on thinking text.
2. **The run was about 480 times smaller than the one published recipe for this draft, and its learning curve cannot
   say whether more data pays.** 2.1M tokens and 180 steps, against 1.02B response tokens and about 25,000 steps in
   NVIDIA's recipe for the same Qwen3.5-0.8B (17 November 2026). The one published attempt at the pilot's size
   (1.8M tokens) also found nothing. The pilot's data fractions also had 24, 48 and 90 steps and 3, 6 and 11 steps of
   warm-up, so the curve measures steps as much as data, and its increments (0.26, 0.15, 0.39%) are at the 0.17%
   noise of the 300 rollouts it was read on.
3. **The step size sat at the edge of what a 180-step run tolerates, and the sweep never found the lower side.** On
   identical batches of unseen text the 2e-5 run's loss is 3% above the 1e-5 run's by the end of the first epoch and
   the 5e-5 run's 17% above. The best rate is the lowest one tried. A run of 4 steps scored below stock.

Five cheaper findings sit under those: a third of the trained weights (the tied embedding table) moved for no gain
at all; the selection set cannot rank what it was asked to rank; checkpoints are rounded to bf16 at a grain as large
as the update; three epochs over 4,000 texts memorise; and the gain sits in thinking text, which the primary score
leaves out.

Under rules G and A the ceiling is known from the recordings: a draft that always proposed the target's own top token
would score 4.98 on greedy text and 3.78 on the default sampler. The fine-tune closed 2.0% and 3.0% of that distance.
Published work puts the reward for better objectives under argmax acceptance at 1 to 3%; NVIDIA puts the learning
rate's worth at about 10% for a draft this size. **Plus 10% on rules G and A is not a number loss changes will
reach. Decide the acceptance rule (the plan's decision 4) before the next pilot, because it sets the loss, the score
and the gate.**

A second pilot that fixes the recipe on the data already recorded and adds 4M tokens for an honest learning curve
costs about what the first one did (section 5).

One incident to act on first: at 18:50:45 the external SSD that holds `runs/flash-1` stopped answering (section 6).

## 1. What the pilot measured, read again

### 1.1 The distance to the ceiling

Rules G and A accept a proposal when the draft's top token is the token the target wrote. The best any draft can do is
propose the target's own top token every time. The recordings hold that token at every position, so the ceiling is a
replay like any other (`review/rule_gains.py`).

| eval, γ = 4 | stock | tuned | ceiling | distance closed |
|---|---|---|---|---|
| greedy text, rule G | 2.803 | 2.847 | 4.980 | 2.0% |
| default sampler, rule A | 2.631 | 2.665 | 3.778 | 3.0% |
| card sampler (0.7 / 0.8), rule A | 2.817 | 2.850 | 4.367 | 2.1% |
| thinking mode, rule A | 2.445 | 2.588 | 3.575 | 12.7% |

Per position, the stock draft's top token is the written token 72.8% of the time on greedy text and 69.7% on the
default sampler, where the target itself writes its top token 86.9% of the time. The target is sure of itself: its top
probability has a median of 0.99, is above 0.9 at 66% of positions and below 0.5 at 10%. So the room is real, and it
is the draft that misses, not the target that is unpredictable. A quarter of the stock draft's misses on greedy text
(26%) fall where the target's top probability is above 0.9; half (48%) where it is between 0.5 and 0.9.

Under rules B and C a draft that matched the target's distribution would be accepted every time, so their ceiling is
5 at γ = 4.

### 1.2 What changed, token by token

The replay keeps acceptance per position, so the two drafts can be compared position by position
(`review/miss_decomposition.py`).

| eval | positions the fine-tune fixed | broke | net |
|---|---|---|---|
| greedy, G | 3.58% | 2.65% | +0.93 |
| default sampler, A | 3.41% | 2.61% | +0.81 |
| card sampler, A | 3.37% | 2.60% | +0.77 |
| thinking, A | 6.18% | 3.00% | +3.18 |

On ordinary text the draft's top token changed at 6 positions in 100 to gain 1. The share it breaks is the same
everywhere, 2.6 to 3.0%; what differs is how much there was to fix. On the transfer split the breaks rise to 3.0 to
3.3% while the fixes on ordinary text stay near 3.5%, which is why transfer gains 0.3 to 0.6% there.

### 1.3 Where the gain is

Tokens per pass at γ = 4, tuned over stock, with 95% intervals from resampling rollouts (both drafts on the same ones):

| | greedy, G | default, A | default, B | default, C | thinking, A | thinking, B | thinking, C |
|---|---|---|---|---|---|---|---|
| eval | +1.6 [1.3, 1.8] | +1.3 [1.1, 1.5] | +4.0 [3.8, 4.2] | +3.6 [3.5, 3.8] | +5.9 [5.3, 6.5] | +8.2 [7.7, 8.6] | +9.3 [8.7, 10.0] |
| transfer | +0.3 [−0.2, 0.9] | +0.6 [0.1, 1.0] | +3.5 [3.2, 3.8] | +3.2 [2.9, 3.4] | +6.9 [5.8, 7.9] | +9.3 [8.5, 10.1] | +10.3 [9.3, 11.5] |

In absolute terms rule A still leads rule C on the default sampler after tuning (2.665 against 2.645) and C leads on
thinking text (2.631 against 2.588). C has the higher ceiling and the steeper response to training.

A held-out evaluation written for this review (`review/heldout_eval.py`: 300 eval rollouts that selected no
checkpoint, 75 per profile, 162,116 positions) gives the quantities the loss trains:

| held out | KL, stock → tuned | TV, stock → tuned | draft's top token is the target's top token |
|---|---|---|---|
| greedy | 0.730 → 0.711 (−2.5%) | 0.285 → 0.261 (−8.3%) | 75.0% → 75.9% |
| default sampler | 0.829 → 0.814 (−1.8%) | 0.309 → 0.287 (−7.2%) | 72.1% → 72.9% |
| card sampler | 0.755 → 0.736 (−2.6%) | 0.290 → 0.266 (−8.1%) | 74.1% → 74.9% |
| thinking | 0.976 → 0.780 (−20.0%) | 0.340 → 0.288 (−15.1%) | 67.9% → 72.0% |
| all four | 0.837 → 0.762 (−8.9%) | 0.309 → 0.277 (−10.4%) | 71.9% → 73.8% |

Thinking text is where the stock draft was furthest from the target and where it learned. On the other three the total
variation fell three to four times as fast as the KL and the top token barely moved. That pattern is sharpening: a
draft that puts more mass on its existing first choice lowers total variation wherever that choice was right, without
learning anything about where it was wrong. The draft's own confidence shows it. Binned by its top probability, the
stock draft is right as often as it says (0.81 confident, 0.79 right; overall error 0.7%). The tuned one says 0.81 and
is right 0.75 of the time (overall 2.6%).

The target's top token is among the draft's first two choices 81.7% of the time and its first four 88.1% (stock); the
fine-tune adds 1.6 and 1.1 points.

### 1.4 What moved inside the model

Each saved checkpoint was compared with the stock weights (`review/weight_delta.py`, `review/weight_cosine.py`).

- **Every tensor moved by the same amount, whatever its gradient.** Root-mean-square change per weight in the chosen
  checkpoint (1e-5, step 120): 1.02e-4 in the embedding table, 0.74e-4 to 0.91e-4 in every other group. It scales
  with the rate: 0.93e-4, 1.66e-4 and 3.86e-4 at 1e-5, 2e-5 and 5e-5, which is 0.53%, 0.95% and 2.2% of the weights'
  own size (3.8% in the MLP projections at 5e-5). This is Adam: its step per weight is about the learning rate and
  does not depend on how large the gradient is.
- **The embedding table moved for nothing.** It is tied to the output layer and holds 254M of the 752M weights. With
  the stock table put back into the tuned checkpoint, the held-out figures do not change: KL 0.7617 against 0.7620,
  total variation 0.2772 against 0.2769, top-token agreement 73.74% against 73.75%, and the same in each profile.
  Rows of the 24,029 tokens that the training data never read, wrote or listed in a top 40 moved 0.33% of their size;
  rows of tokens it did read, 0.50%.
- **Half and half KL and TVD is the KL run.** The weight changes of `mix` and `kl` have a cosine of 0.96; `kl` and
  `tv` 0.50. Their scores track each other checkpoint by checkpoint. KL's gradient is much the larger, so the sweep
  compared two losses, not four.
- **Other batches, same direction.** The chosen run and the run on half the data (its texts are among the full
  set's, batched differently, for half the steps) have a cosine of 0.61. The move is not noise; it is a consistent
  direction that pays little on the scored quantity.

## 2. What published recipes do

| | data from the target | steps | per step | rate | loss | source |
|---|---|---|---|---|---|---|
| this pilot | 4,000 texts, 2.14M tokens, 3 epochs | 180 | 35,600 positions, about 67 texts | 1e-5 best of 1e-5 to 5e-5; 22 steps of warm-up | KL + TVD on the raw top 40 and a tail | |
| NVIDIA, Qwen3.5-0.8B for Qwen3.8-27B | 199,998 texts, 1.02B response tokens, 2 epochs | about 25,000 (derived) | 16 texts of up to 12,288 tokens | 3e-5 after a sweep (1e-5 for the 4B) | TVD after the serving top-k and top-p on both sides, top 20 recorded | [announcement](https://nvidia.github.io/Model-Optimizer/announcements/20261117-qwen38-27b-external-drafts-lpx.html), [card](https://huggingface.co/nvidia/Qwen3.5-0.8B-Qwen3.8-27B-Draft) |
| Xia et al., Qwen3-0.6B for Qwen3-8B | 60,000 texts of up to 2,048 tokens, 6 epochs | not stated | not stated | 1e-5 | KL, or windowed TV at the evaluation temperature | [arXiv 2609.24150](https://arxiv.org/abs/2609.24150) |
| Hong et al., Llama-3.2-1B for 8B domain targets | 2,000 to 19,000 texts, 3 epochs | 750 to 7,100 (derived) | 8 texts | 2e-5 (1e-6 online or under domain shift) | forward KL | [arXiv 2503.07807](https://arxiv.org/abs/2503.07807) |
| Meng, a 1.5B for a 7B of its family | 10,279 texts, 1.82M tokens, LoRA rank 32 | not stated | not stated | not stated | not stated; three token weightings | [arXiv 2610.30644](https://arxiv.org/abs/2610.30644) |
| DistillSpec, T5-Small for T5-XL | task sets, generated as it trains | 300,000 | 32 texts | 3e-4, Adafactor, 5,000 steps of warm-up | chosen per task | [arXiv 2310.08461](https://arxiv.org/abs/2310.08461) |

What they report, where it bears on the pilot:

- **Learning rate is the large knob.** NVIDIA: "Learning rate had by far the largest effect, worth around 10% in
  unbounded acceptance length for the two small drafts. Loss choice, learning rate schedule and batch size each moved
  results by about 1% or less."
- **Under argmax or greedy acceptance, the loss hardly matters.** Acceptance-aware objectives gain 0.5 to 1.8% at
  temperature 0 and 3.5 to 8.2% at temperature 1 over KL ([LK losses](https://arxiv.org/abs/2602.23881)); 0.2 to
  0.45% greedy and 5 to 15% at temperature 1 (Xia et al.). A fixed half-and-half KL and TV gave almost nothing over
  KL in the LK paper (under 1%); pure TV from a weak start is far worse. With a draft that proposes its top token
  against a sampled target, acceptance is the target's probability of that token (LK losses, appendix D), which is
  rule A.
- **The pilot's size has one published neighbour, and it found nothing.** Meng's LoRA on 1.82M tokens of target text
  left accepted length where it was (4.990 untuned, 4.947 to 4.961 tuned under sampling), although top-token
  agreement on the tokens it aimed at rose from 0.645 to 0.709.
- **What a full-size run reaches.** NVIDIA's tuned 0.8B has an acceptance length of 4.09 against 3.85 for the 27B
  target's own MTP head, and is slightly behind it at draft length 7. No untuned baseline is given, so the gain from
  its 1B tokens is not known. The nearest cases with a baseline suggest 5 to 15% from aligning a pretrained draft to a
  general chat target, and 13 to 37% when the target's domain is new to the draft (Hong et al.).
- **The stock draft starts high.** Untuned drafts a hundred or more times smaller than their target accept 0.53 to
  0.62 of proposals under sampling and 0.61 to 0.75 greedy in [Leviathan et al.](https://arxiv.org/abs/2211.17192).
  The stock 0.8B's 0.70 and 0.73 against a target 150 times its size are at the top of that, which leaves less to
  gain than in the cases above.
- **Size of the draft against tuning.** On NVIDIA's data the tuned 4B takes 28 to 50% more tokens per step than the
  tuned 0.8B.
- **The pilot's kind of data is the right kind.** Text the target wrote, with its probabilities, is what every
  2025 and 2026 recipe uses. Keeping the top 8 to 20 probabilities and one tail bucket is common and has been shown
  not to matter for acceptance ([Lee et al.](https://arxiv.org/abs/2610.29013): top 8 against top 64, −0.3%).
- **Selecting tokens is the one argmax lever with evidence.** [AdaSPEC](https://arxiv.org/abs/2510.19779) trains
  only on the 40% of tokens where a first distilled copy improved most and reports 1 to 5 points of greedy acceptance
  over plain distillation, 15 at most, still positive for a 0.5B draft and a 32B target.

## 3. The issues, most critical first

### 3.1 The gate scores the top token, the loss trains the distribution

*What the run shows.* Sections 1.2 and 1.3: 7 to 8% less total variation and 2% less KL on ordinary text for under
one point of top-token agreement, a draft that became overconfident, and gains under B and C three times those under
A. The loss is taken on the raw distribution (top 40 and a tail), while the mesh draws after top-k 20 and top-p 0.95,
so part of what it trains is mass the target never draws from. The cross-entropy term of `mix-ce` could not show
anything: at weight 0.2 next to KL it tracked `mix` checkpoint by checkpoint.

*What the literature says.* Section 2: under argmax acceptance every objective lands within 1 to 3% of KL; under
sampled acceptance the TV family is worth 4 to 15%. NVIDIA's chosen loss for this same draft applies the serving
filter to both sides.

*What to change.*
- Decide the rule first. If the mesh will build C, score, select and gate on C, and train on the served
  distribution: the teacher's top 40 cut to top-k 20 and top-p 0.95 at the rollout's temperature (exact from the
  recordings), the draft cut the same way, total variation between the two with a KL anchor whose weight falls as
  acceptance rises (the LK schedule). On greedy text the served target is one token and the loss is its
  cross-entropy.
- If the mesh keeps G and A, stop sweeping divergences. Add top-token agreement to what is logged, and try the one
  argmax method with evidence: restrict the loss to the positions where a first pass improved most (AdaSPEC), with
  the pilot's own checkpoint as that first pass.
- Either way, restate G3 (a) against the ceiling of section 1.1 and say whether thinking text counts. On rule A the
  whole distance from stock to a perfect draft is 44% on the default sampler; 10% is a quarter of it.

### 3.2 The run was two orders of magnitude too small to judge, and its learning curve cannot say what more data buys

*What the run shows.* 180 steps is shorter than the warm-up alone of several published recipes (they run from 60 to
5,000 steps). The learning curve's four points had 24, 48, 90 and 180 steps under one schedule, so their warm-ups were
3, 6, 11 and 22 steps, and the smallest run's first checkpoint (4 steps) scored 0.4% below stock. Each point is the
best of six checkpoints on 300 rollouts, where a tuned-against-stock gain has a standard error of 0.17%. The slope,
0.27% a doubling, is therefore real but coarse, and it is the slope of this recipe, not of the data. In every run the
best checkpoint comes before the third epoch: the training loss goes 0.56, 0.44, 0.37 by epoch, the second and third
on text seen before, while the score stays flat.

*What the literature says.* Recipes that work use 10⁴ to 10⁶ texts and 10³ to 3 × 10⁵ steps. Instability on small
data comes from too few iterations, not from the data's size: subsampling to 1,000 examples at the same number of
epochs broke fine-tuning, and keeping the number of iterations restored it
([Mosbach et al.](https://arxiv.org/abs/2006.04884)). No learning curve has been published for aligning a pretrained
draft to a general target, so this one has to be measured here.

*What to change.*
- Give every data size the same number of steps, the same batch and the same warm-up in steps, and read each at the
  checkpoint a held-out loss selects. Small sets then show their limit as earlier overfitting, not as under-training.
- Read the curve on held-out KL, total variation and top-token agreement as well as τ(4). They are continuous or
  per-position and resolve what 300 rollouts of τ cannot.
- Record 4M more tokens before deciding the full size (7.4 hours of the pilot's teacher, about $14), for points at
  0.7M, 2M and 6M.
- G3 (c) asks for 1.5% a doubling. A total of 10% spread over the nine doublings from 2M to 1B tokens is 1.1% a
  doubling, so the rule as written stops any run of this kind. State it as a price per percent instead.

### 3.3 The step size was at the edge for a run this short

*What the run shows.* The three rates saw identical batches. On text never seen before (the first epoch), in steps
of ten, the loss relative to the 1e-5 run:

| steps | 1 to 10 | 11 to 20 | 21 to 30 | 31 to 40 | 41 to 50 | 51 to 60 |
|---|---|---|---|---|---|---|
| 2e-5 | −0.8% | 0.0% | +1.7% | +2.5% | +2.9% | +3.0% |
| 5e-5 | −0.3% | +4.4% | +10.9% | +13.2% | +15.1% | +16.8% |

The selection score, against stock, by step (30, 60, ... 180): 1e-5: +1.0, +1.3, +1.3, +1.5, +1.1, +1.1%. 2e-5: +0.1,
+0.2, +0.1, +0.6, +0.3, +0.4%. 5e-5: −3.7, −4.3, −3.3, −2.1, −1.8, −1.7%. On re-seen text the order reverses: by the
third epoch the 5e-5 run's training loss is 27% below the 1e-5 run's. Higher rates memorise faster and generalise
worse, from the second ten steps on. Held out, the 5e-5 checkpoint has 10% more KL than stock on ordinary text and
less total variation: sharper and wrong more often.

*What the literature says.* Adam's first step moves every weight by exactly the learning rate, and the usual rule for
warm-up without tuning is 2/(1 − β₂) steps, 2,000 at the default β₂
([Ma and Yarats](https://arxiv.org/abs/1910.04209)); the whole pilot is 180. Published rates for pretrained 0.5B to 1B
drafts are 1e-5 to 3e-5, applied for thousands of steps at 8 to 16 texts a step. For Adam the rate scales with the
square root of the batch ([Malladi et al.](https://arxiv.org/abs/2205.10287)), and small batches tolerate a wider
range of rates ([Marek et al.](https://arxiv.org/abs/2507.07101)). Gradient clipping does not limit Adam's step, which
does not depend on the gradient's scale.

*What to change.*
- `micro_per_step: 1`: about 4,500 loss positions and 8 texts a step, 480 steps an epoch on the present data.
- Warm-up as a number of steps, 100, not a share of the run.
- Sweep the rate downward and on both sides of the square-root equivalent of today's best (1e-5 at 35,600 positions
  is 3.5e-6 at an eighth of that): 2e-6, 4e-6, 8e-6, 1.6e-5.
- Two epochs at most. Keep every checkpoint of the runs that matter.

### 3.4 A third of the trained weights moved for nothing

*What the run shows.* Section 1.4: the tied embedding table took the same step as every other tensor and contributed
nothing measurable; rows of tokens the data never showed moved two thirds as far as rows it did.

*What the literature says.* With tied weights every row of the vocabulary gets a small gradient from the softmax at
every position, pushed in a common direction ([Gao et al.](https://arxiv.org/abs/1907.12009)); Adam makes the size of
a row's step nearly independent of how often its token occurs ([Kunstner et al.](https://arxiv.org/abs/2402.19449));
the embedding and the output layer have the lowest gradient signal-to-noise of any module
([Wen et al.](https://arxiv.org/abs/2605.05794)). Practice is to freeze them, or give them a rate 2 to 10 times
smaller.

*What to change.* Freeze `embed_tokens` (the output layer goes with it). The body can still change which token wins.
It removes 254M weights and their optimiser state from training, and the drift of rows for tokens the run never
shows, which is the part that would hurt text unlike the training data. It is also the half of LoRA worth having
here: LoRA's defaults freeze the embeddings, and nothing published shows low rank itself helping a draft.

### 3.5 The measurement cannot rank what it was asked to rank

*What the run shows.*
- 300 rollouts resolve a tuned-against-stock gain to ±0.17% (one standard deviation, paired). The four losses at
  2e-5 span 0.35%; the curve's increments are 0.15 to 0.39%; the steps of a run differ by 0.2%.
- The best of six checkpoints is chosen on the rollouts that scored them. It did not inflate this result (+1.40% on
  the 898 eval rollouts that selected nothing) but it will once differences are this small.
- One seed. The run-to-run spread is not known.
- The log has the training loss and τ(4). It has no held-out loss, no top-token agreement, no gradient norm and no
  row for step 0, so "below stock" and "sharpening" could only be seen by evaluating afterwards.
- `config.json` in every run directory records the base rate and loss, not the run's: `{"loss": w, "lr": lr, ...,
  **cfg}` lets `cfg` overwrite both (`mix-lr1e-05/config.json` says 2e-05). `result.json` and `metrics.jsonl` are
  right.

*What to change.* Score checkpoints on all 1,198 greedy and default eval rollouts (about 80 s a checkpoint on the
pilot's trainer; ±0.09%), and under the rule the mesh will build. Record a fresh test split of 300 prompts for the
final figure (about 0.4M tokens under the four profiles, 45 minutes of teacher). Log held-out KL, total variation,
top-token agreement, positions fixed and broken, and the gradient norm, from step 0. Two seeds for the two best
configurations. Put `**cfg` first.

### 3.6 What is scored is not what would ship

*What the run shows.* Checkpoints are saved as bf16, and the stock weights sit exactly on the bf16 grid. In the chosen
checkpoint 27% of all weights are bit for bit the stock value and 30% moved exactly one grid step; in the 8-step
checkpoint 62% are unchanged. The update and the grid are the same size. Today it costs nothing (the saved file
scores 2.7832 on the selection set, the weights in memory 2.7823), but lower rates are where the sweep points, and a
smaller update is mostly rounding once saved, as the 8-step checkpoint already is.

Separately, replay runs the bf16 checkpoint while the mesh would run a Q4_K_M file whose top token differs from
bf16's at 9 to 10% of positions. That is ten times the net share of positions the fine-tune gained (0.9%). Whether
the tuned draft's advantage survives it has not been measured for this pair.

*What the literature says.* In bf16 training, rounding to nearest cancels small updates
([Zamirai et al.](https://arxiv.org/abs/2010.06192)). Quantised drafts can hold their acceptance (Meta's EAGLE drafts:
2.79, 2.79 and 2.76 tokens per call at bf16, FP8 and INT4), so the Q4 question is open, not lost.

*What to change.* Save float32 (3 GB a checkpoint), or assert after saving that the reloaded file reproduces the
score. Before trusting any level 1 gain, replay stock and tuned through the GGUF that would ship, at Q4_K_M and Q8_0.

### 3.7 Three epochs over 4,000 texts memorise

*What the run shows.* Training loss on re-seen text falls 15 to 34% each epoch while unseen text improves 2 to 5%
within the first epoch and the selection score peaks at the end of the second.

*What to change.* More texts and at most two passes (NVIDIA: two over 200,000). Select on a held-out loss. Averaging
the weights of the later checkpoints, or stepping part of the way from stock to tuned, are free things to try on a
finished run; the published gains in language fine-tuning are tenths of a point
([Wortsman et al.](https://arxiv.org/abs/2109.01903)).

### 3.8 The gain sits where the score does not look

*What the run shows.* Thinking text is 25% of the training tokens and carries most of the gain: KL −20%, +5.9% under
rule A, +9.3% under C on eval and +10.3% on transfer. The primary score is greedy and default-sampler text only.

*What the literature says.* A draft has to be trained on the reasoning mode it will serve, and NVIDIA's advice is to
match the data mixture to production traffic. Flash-Next's card lists thinking as its default mode.

*What to change.* Say how much of the mesh's traffic will think, weight the gate and the data by it, and report
thinking text as a gate of its own.

## 4. What not to spend the next pilot on

- **More divergences under rules G and A.** The pilot's four were two, and published objectives differ by 1 to 3%
  there.
- **LoRA as a remedy.** At this size it found nothing (Meng), and it was slightly worse than full weights elsewhere
  ([OmniDraft](https://arxiv.org/abs/2507.02659)). Freezing the embeddings is the part of it that the run supports.
- **The draft's own text as training data.** A proposal counts only while the text so far is the target's, as the
  plan says; the gains published for on-policy stages are for block and feature drafters.
- **A larger top K.** Forty already covers what the mesh's sampler can draw.
- **Untying the embedding.** It would add 254M weights to learn what the swap test says is not being learned.

## 5. A next pilot

The plan's answer to a failed G3 (a) is to revisit loss and learning rate once. This is that revisit, on the
recordings already made, followed by the one measurement the first pilot could not make.

**Before renting anything.**

1. Decide the acceptance rule and whether thinking text counts (yours).
2. Code: frozen embeddings; warm-up in steps; `micro_per_step` 1; float32 checkpoints with a reload check; held-out
   KL, total variation, top-token agreement and fixed and broken positions logged from step 0; selection on 1,198
   rollouts under the chosen rule; a loss option on the served distribution; a learning curve at fixed steps; the
   `config.json` order.
3. On the present checkpoints, the four checks of section 6 that the drive interrupted.

**On a trainer (24 GB is enough).** Each run on 2.14M tokens for two epochs is about 40 minutes with its evaluations,
$0.25 at the pilot's price.

| arm | what it settles | runs |
|---|---|---|
| rate: 2e-6, 4e-6, 8e-6, 1.6e-5 at 4,500 positions a step, embeddings frozen, present loss | where the optimum is | 4 |
| embeddings trained, at the best rate | that freezing is free | 1 |
| loss on the served distribution: KL, and KL moving to TV | what rule C is worth with a loss made for it | 2 |
| token selection (AdaSPEC) with the pilot's checkpoint as reference | the argmax lever | 1 |
| second seed for the best two | the noise between runs | 2 |

Ten runs, about seven hours, about $3.

**On a teacher.** 4M more train tokens and a 300-prompt test split: about 8 hours of recording at the pilot's 150
tokens a second, about $20 with bring-up. Then three runs of 1,500 steps on 0.7M, 2M and 6M tokens for the curve
(under 3 hours, $1). Stock and tuned replayed through their Q4_K_M and Q8_0 files.

**What it should end with.** The best rate and whether it is inside the sweep. The gain under the chosen rule with
its interval, against the ceiling. A slope per doubling on held-out loss and on τ(4), from which the full size and
its price follow. If the mesh keeps rule A and the slope on ordinary text stays near 0.3% a doubling, the
conclusion is that the stock draft is the draft, and the money goes to the acceptance rule, the draft length and the
target's own MTP head, which the plan's level 2 has still to measure.

Two measurements bound what training has to beat and cost minutes: the stock Qwen3.5-2B through replay (the plan's
optional arm; on NVIDIA's data size bought 28 to 50%), and the MTP arm of level 2 (community runs on Flash-Next
report 0.85 to 0.91 of its proposals accepted on code and 0.35 to 0.55 on prose).

## 6. Not finished, and one incident

**The external SSD stopped answering at 18:50:45.** The kernel log has `Portable SSD ... pipe stalled` on the USB bus
followed by `disk5s1: I/O error` and APFS read failures, more than 600 lines by 18:55. Nothing earlier today. The
volume still shows as mounted with 118 GiB used, but directories list empty and files return input/output errors.
This review only ever read from that drive; it was reading a checkpoint when the bus stalled. Nothing has been
written to it or done to it since. The rented machines are destroyed, so unless you have another copy this drive
holds the run. Suggested order: eject it (force if it will not), reconnect on another port or cable, run First Aid,
then `infra/collect.sh verify flash-1 trainer` and `infra/collect.sh verify flash-1 teacher`, which check every file
against the manifests. The internal disk has 8 GB free, so the run cannot be copied back to it as it is.

**Four checks on the existing checkpoints did not run** because of it. They need no training and about two minutes
each on this Mac once the drive is back (`review/heldout_eval.py`):

- the `kl`, `tv` and `mix-ce` checkpoints under rules B and C (the sweep only scored G and A);
- weights part of the way and beyond, stock + 0.5, 1.5 and 2 times the tuned change, to see whether the chosen run
  stopped short or went too far;
- held-out KL for the three data fractions, a finer learning curve than τ(4);
- the embedding swap on transfer text, where drifted rows should matter most.

`heldout_eval.py` holds three copies of the weights in memory; with 8 GB of disk left for swap, run one checkpoint at
a time.

## 7. How each number was made

Scripts are in [`review/`](review/), their outputs in `review/out/`. All run from the repository root with
`uv run python`, read `runs/flash-1/trainer`, and change nothing there.

| script | reads | gives |
|---|---|---|
| `rollout_stats.py` | rollouts | tokens by profile and source, the target's top probability and entropy, what `seq_len` drops (0.03% of train positions) |
| `rule_gains.py` | both replays' `accept.parquet`, eval and transfer rollouts | τ(4) by split, profile and rule with paired intervals; the ceiling of rules G and A |
| `miss_decomposition.py` | the same | positions fixed and broken; misses by the target's top probability |
| `heldout_eval.py` | eval rollouts, stock weights, checkpoints | KL, TV, top-token agreement, top-k coverage, calibration, acceptance under every rule; weight swaps and mixes |
| `loss_mass_calibration.py` | its per-position output | loss mass and gain by the target's confidence; calibration |
| `weight_delta.py`, `weight_cosine.py` | stock weights, checkpoints, train rollouts | change per tensor group, share of weights left on the bf16 grid, embedding rows by token class, cosines between runs |
| `selection_noise.py` | replays | the selection set's score from the saved files; its paired standard error at 300, 600 and 1,198 rollouts |
| `lr_curves.py` | `metrics.jsonl` | losses of the three rates on identical batches; checkpoint scores against stock |
| `missed_tokens.py` | replays, tokenizer | the tokens the stock draft misses most |

Checks on the review's own evaluation: its acceptance per position equals the trainer's replay at 99.7% of positions
for both drafts (float32 on this Mac against bf16 on the trainer), rules B and C within 0.003 on average, and its
table of gains reproduces the README's.

Positions with the target's top probability under 0.7 are 22% of positions, hold 49% of the KL and gave 30% of the
net top-token gain; positions above 0.9 are 65%, 29% and 48%. The loss spends half its mass where the target itself
is unsure.

## Sources

Draft training: [NVIDIA Model Optimizer, 17 November 2026](https://nvidia.github.io/Model-Optimizer/announcements/20261117-qwen38-27b-external-drafts-lpx.html)
and its [model card](https://huggingface.co/nvidia/Qwen3.5-0.8B-Qwen3.8-27B-Draft) ·
[DistillSpec](https://arxiv.org/abs/2310.08461) · [Hong et al.](https://arxiv.org/abs/2503.07807) ·
[Meng](https://arxiv.org/abs/2610.30644) · [Xia et al.](https://arxiv.org/abs/2609.24150) ·
[LK losses](https://arxiv.org/abs/2602.23881) · [AdaSPEC](https://arxiv.org/abs/2510.19779) ·
[Lee et al., target regeneration](https://arxiv.org/abs/2610.29013) · [OmniDraft](https://arxiv.org/abs/2507.02659) ·
[Leviathan et al.](https://arxiv.org/abs/2211.17192) · [Daliri, Musco, Suresh](https://arxiv.org/abs/2408.07978)

Optimisation and method: [Ma and Yarats](https://arxiv.org/abs/1910.04209) ·
[Mosbach et al.](https://arxiv.org/abs/2006.04884) · [Malladi et al.](https://arxiv.org/abs/2205.10287) ·
[Marek et al.](https://arxiv.org/abs/2507.07101) · [Gao et al.](https://arxiv.org/abs/1907.12009) ·
[Kunstner et al.](https://arxiv.org/abs/2402.19449) · [Wen et al.](https://arxiv.org/abs/2605.05794) ·
[Zamirai et al.](https://arxiv.org/abs/2010.06192) · [Wortsman et al.](https://arxiv.org/abs/2109.01903) ·
[Meta, drafts at scale](https://arxiv.org/abs/2508.08192)

The notes behind them, with every claim's link and what could not be verified:
`research_notes/Draft model training review/` (`draft_distillation_recipes.md`, `kd_loss_design.md`,
`finetuning_stability.md`, `qwen_family_specifics.md`, `beyond_single_chain_drafts.md`).
