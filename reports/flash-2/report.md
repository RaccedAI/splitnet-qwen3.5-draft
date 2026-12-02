# Run flash-2: the second pilot, trainer part

Written 2026-11-30 from the raw files of `runs/flash-2`. This is the trainer part of the second pilot that
[`training-review.md`](../flash-1/training-review.md) sets out in its section 5: the kit's sweep
(`configs/train.yaml`) on the rollouts run flash-1 recorded, 2.14M train tokens from 4,000 prompts. Nothing new was
recorded and no teacher or ring was rented. One rented GPU ran the sweep's 13 configurations, then one learning rate
below the sweep's lowest, then a replay of every kept checkpoint over all 2,198 eval and transfer rollouts under
every acceptance rule. The work took 10.0 hours and $4.16. The machine was rented for 17.6 hours and $7.32, because
its release waited overnight for an approval (section 9). Every figure is written by [`analysis.py`](analysis.py)
from the run's files (section 11). The same figures are on the page
[Flash-2 Pilot Outcome](https://claude.ai/artifact/3GhPd9QmLnrtKu7GJc2Xbi).

The kit's own tables for this run (`draftkit report`) are in [`kit/report.md`](kit/report.md). `draftkit report
runs/flash-2` without `--out` would write over this file.

## The short version

**G3 (a) fails again, by nearly the same distance, and this time with the recipe fixed.** The chosen checkpoint
yields 1.85% more tokens per pass than the stock draft on eval (95% interval 1.70 to 2.00) and 0.95% more on transfer
(0.62 to 1.28). The gate wants 10% and 5%. The first pilot had 1.42% and 0.44%. The best of the 14 configurations
has 1.89% on eval.

1. **Fixing the recipe was worth 0.4%.** Every fault the review found in the first recipe is changed in this one
   (section 1.1). Set against the first pilot's checkpoint on the same rollouts, the new one yields 0.43% more on
   eval (0.31 to 0.55) and 0.47% more on transfer (0.18 to 0.73). It breaks a quarter fewer positions than the first
   one did and fixes somewhat fewer. Under rules G and A it covers 3.0% of the distance from the stock draft to a
   perfect one, and the gate's +10% is 16.4% of that distance.
2. **The best learning rate is 2e-6, and the result is flat below it.** The sweep's best rate was again its lowest,
   so one run was added at 1e-6. It is level with the chosen checkpoint: +0.03% (−0.05 to 0.11). At 4e-6 the draft
   is 0.28% worse (0.17 to 0.38), and at 1.6e-5 it ends below stock.
3. **Nothing aimed at rules G and A moved them.** Taking the loss on the 40% of positions where a trained draft
   gains most: +0.01% against the chosen checkpoint (−0.04 to 0.06). Training the embedding table: −0.01% (−0.04 to
   0.02), for 2.8 GiB more memory. Another order of the data: −0.01% (−0.10 to 0.08), which is the noise the others
   are read against.
4. **A loss on the distribution the mesh draws from is the one change that showed.** `lk-served` is level with the
   chosen checkpoint on eval under rules G and A and 0.34% better on transfer (0.14 to 0.55). Read under rule C it
   gains 3.49% on eval and 3.28% on transfer, where the chosen checkpoint gains 2.57% and 1.80%. On thinking text
   under rule C it gains 10.5% on eval and 12.1% on transfer. It is the best checkpoint of the run under every
   reading. KL alone on the same distribution, `kl-served`, is worse than the standard loss under every reading.
5. **Rule C gains more in percent, from a lower start.** With the stock draft, rule C yields 3.0% fewer tokens per
   pass than rule A on the default sampler. After `lk-served` the two are level there, 2.685 against 2.676, and rule
   C leads by 2.6% on thinking text. Against what the mesh has today, the stock draft under rule A, building rule C
   and training for it is worth 2.0% on the default sampler and 8.8% on thinking text. Training alone, under rule
   A, is worth 1.7% and 6.1%.
6. **More of the same data adds 0.3% a doubling.** With every size given the same 952 steps, the three doublings
   from 0.28M to 2.14M tokens added −0.01%, +0.32% and +0.33% on eval. The kit's rule for G3 (c) asks for 1.5% and
   suggests recording nothing more. At that slope the 4M tokens the review priced at about $20 would add half a
   percent, and ten times the data, 21.4M tokens, projects to +2.6% to +3.0% on eval. On thinking text the last
   doubling added nothing.
7. **The second epoch memorises.** At the chosen rate the training loss is 13.6% lower on the second pass, on text
   seen once before, and the same loss on unseen text does not move. What the second pass does is sharpen the
   draft: KL gives back a point and total variation falls another 1.5. Rule C reads that as 0.3 points, rules G and
   A as nothing.

G3 (b) passes as before: 1.92× the no-draft speed where the gate wants 1.2×. The stock draft alone projects to
1.89×.

**What this leaves.** The review named this pilot's test in advance: "If the mesh keeps rule A and the slope on
ordinary text stays near 0.3% a doubling, the conclusion is that the stock draft is the draft". The slope is 0.32%,
and the recipe is no longer in question: its rate, the embedding table, the order of the data, the positions the
loss is taken on and the loss itself were each varied, and only the last moved anything. So under rules G and A I
would stop training this draft and not rent the teacher for more recordings. If one checkpoint is kept, it is
`lk-served/ckpt-000950`. The acceptance rule and whether thinking text counts are still yours to decide, as the
review's first item says; points 4 and 5 are the numbers for that decision. Section 10 lists what this run did not
do: no GGUF replay, no level 2, no new test split.

**An overrun to know about.** The work ended at 23:54 and cost $4.16. The command that releases the machine then
needed an approval in this session, which came at 07:28, so the machine stood idle for 7.6 hours and the rented time
is $7.32 where about $5 was expected. It is destroyed, and its 172 files matched their checksums here first.

## 1. What ran

### 1.1 The recipe

The kit holds the recipe the review asked for. What differs from the first pilot's, and the section of the review
that asked for it:

| | first pilot (flash-1) | this run | review |
|---|---|---|---|
| loss positions a step | about 35,600, in eight micro-batches | about 4,500, in one: 476 steps an epoch | 3.3 |
| length | 180 steps, three epochs | 952 steps, two epochs | 3.3, 3.7 |
| warm-up | a share of the run, 22 steps | 100 steps | 3.3 |
| learning rates | 1e-5, 2e-5, 5e-5 | 2e-6, 4e-6, 8e-6, 1.6e-5 | 3.3 |
| embedding table, 254M of 752M weights | trained | frozen, and trained in one arm | 3.4 |
| checkpoints | bf16 | float32 | 3.6 |
| selection | the best of 6 checkpoints on 300 eval rollouts | the best of 11 on 800; the other 398 check the choice | 3.5 |
| logged at each checkpoint | τ(4) | τ(4), the score under rule C, held-out KL, total variation and top-token agreement, positions fixed and broken, all from step 0 | 3.5 |
| orders of the data | one | a second for the best two configurations | 3.5 |
| losses | KL, TV, their mix, the mix with cross-entropy | the mix; two losses on the distribution the mesh draws from; the mix on 40% of positions | 3.1 |
| learning curve | 24, 48, 90 and 180 steps for the four sizes | 952 steps for every size | 3.2 |

The loss is the first pilot's `mix`: half KL and half total variation against the target's recorded top 40 and a tail
bucket. The rate follows a warm-up of 100 steps and then a cosine to zero. A step is about 4,483 loss positions from
8 rollouts.

### 1.2 The configurations

Thirteen configurations are the kit's sweep. Each ran 952 steps and was scored at 11 checkpoints on the 800
selection rollouts, where the stock draft scores 2.730, or 2.690 with the default sampler read under rule C. A
configuration keeps one checkpoint: its best by primary score, or its best under C if its loss is made for that
rule. In the order they ran:

| configuration | what it changes | what it settles | kept step | primary, over stock | under C |
|---|---|---|---|---|---|
| `mix` | the kit's base: the mix at 4e-6 | where the best rate is | 855 | +1.53% | +2.70% |
| `mix-lr2e-06` | 2e-6 | | 475 | +1.79% | +2.51% |
| `mix-lr8e-06` | 8e-6 | | 952 | +0.95% | +2.23% |
| `mix-lr1.6e-05` | 1.6e-5 | | 952 | −0.42% | +0.76% |
| `mix-lr2e-06-emb` | the embedding table trained, at the best rate | whether freezing costs anything | 475 | +1.77% | +2.51% |
| `mix-seed1` | another order of the data, at 4e-6 | the noise between two runs | 950 | +1.49% | +2.65% |
| `mix-lr2e-06-seed1` | another order of the data, at 2e-6 | | 855 | +1.78% | +2.77% |
| `kl-served` | KL on the distribution the mesh draws from, at the best rate | what rule C is worth with a loss made for it | 760 | +1.54% | +2.08% |
| `lk-served` | on that distribution, KL giving way to total variation as acceptance rises | | 950 | +1.75% | +3.44% |
| `mix-lr2e-06-top0.4` | the mix on the 40% of positions where the chosen checkpoint is furthest ahead of the draft in training | the lever for rules G and A | 950 | +1.80% | +2.55% |
| `mix-lr2e-06-data0.125` | the first eighth of the train rollouts, 0.28M tokens | what more data buys | 95 | +1.14% | +2.02% |
| `mix-lr2e-06-data0.25` | the first quarter, 0.55M | | 190 | +1.15% | +2.16% |
| `mix-lr2e-06-data0.5` | the first half, 1.07M | | 475 | +1.47% | +2.49% |
| `mix-lr1e-06`, added | 1e-6 | whether the best rate is inside the range tried | 760 | +1.77% | +2.69% |

The first ten are the review's table of trainer arms. The three sizes of data are the kit's learning curve on the
recordings that exist; the review had put its curve on recordings still to be made. The review asked for token
selection with the first pilot's checkpoint as its reference; the kit takes this sweep's own chosen checkpoint.

Two things ran after the sweep and are not the kit's. Both went through the kit's commands, from
[`extras.sh`](extras.sh):

- **One rate below the sweep's lowest, 1e-6.** The sweep's best rate was its lowest, as in the first pilot, and the
  review asks this pilot to end with "the best rate and whether it is inside the sweep". The rule set before it ran
  was to go on to 5e-7 only if 1e-6 beat 2e-6. It did not, so one rate was added.
- **A replay of every kept checkpoint** over all 2,198 eval and transfer rollouts under rules G, A, B and C. The sweep
  scores its configurations on the 800 selection rollouts and replays only its chosen checkpoint in full, so without
  this the arms could be compared only on the rollouts that chose them, and not on thinking text or on transfer.

### 1.3 The machine and the day

One RTX 5000 Ada (32 GB) in Florida at $0.416 an hour. Times are CET, on 29 November unless said.

| | |
|---|---|
| 13:53 | rented |
| 13:59 | the stock draft's replay. The trainer's copy of the rollouts, sent from the first pilot's files, equals the teacher's manifest of run flash-1 by sha256 |
| 14:04 to 22:32 | the sweep: 13 configurations in 8 h 27 min, 37 to 42 minutes each |
| 22:32 to 22:35 | the chosen checkpoint's replay |
| 22:35 to 23:13 | the added rate |
| 23:13 to 23:54 | 13 replays of a little over 3 minutes each |
| 23:58 | the release is sent and waits for an approval (section 9) |
| 07:28 to 07:30 on the 30th | the last pull, 172 files (43.0 GB) checked against the machine's manifest, the machine destroyed |

Of one configuration, training is about 26 minutes at 2,700 loss positions a second and the 11 evaluations are a
minute each.

### 1.4 The data it trained on

The train set is the first 4,000 rollouts of run flash-1's train manifest. A rollout is a prompt from a public
dataset and the reply the target wrote to it: Qwen3.8-Flash-Next as its Q4_K_M file under llama.cpp, up to 1,024
written tokens. Only the first user turn comes from the dataset; the datasets' own answers are not used. For every
written token the recording holds the target's 40 most likely tokens with their log-probabilities before sampling,
and the loss sets the draft's distribution against them at that position. The prompt is context and carries no loss.

In all there are 2,139,524 written tokens, a median of 431 a rollout. 988 rollouts (24.7%) ran into the 1,024 limit,
and they hold 47% of the tokens. The prompts are short, a median of 85 tokens.

By prompt source, each pinned to a revision in [`configs/prompts.yaml`](../../configs/prompts.yaml):

| source | what the prompt is | rollouts | share | written tokens | share | tokens a rollout | ran into the limit |
|---|---|---|---|---|---|---|---|
| `ultrachat` | UltraChat 200k: the first user turn of a conversation | 771 | 19.3% | 559,261 | 26.1% | 725 | 49.9% |
| `magicoder` | Magicoder OSS-Instruct 75K: a coding problem | 1,065 | 26.6% | 522,249 | 24.4% | 490 | 20.7% |
| `oasst2` | OpenAssistant oasst2: the first message of a conversation | 544 | 13.6% | 405,323 | 18.9% | 745 | 43.2% |
| `aya` | Aya: a prompt in a language other than English | 529 | 13.2% | 270,037 | 12.6% | 510 | 18.9% |
| `dolly` | Dolly 15k: an instruction, with its context where it has one | 499 | 12.5% | 202,608 | 9.5% | 406 | 8.8% |
| `gsm8k` | GSM8K: a maths word problem | 592 | 14.8% | 180,046 | 8.4% | 304 | 0.7% |

Chat and instructions are a little over half of the tokens, code a quarter. By the sampler setting the reply was
written with:

| profile | sampler | rollouts | share | written tokens | share | tokens a rollout | ran into the limit |
|---|---|---|---|---|---|---|---|
| `mesh-default` | the mesh's default: temperature 1.0, top-p 0.95, top-k 20 | 2,359 | 59.0% | 1,195,416 | 55.9% | 507 | 22.1% |
| `thinking` | the same with thinking on, at low, medium or xhigh effort | 798 | 20.0% | 528,082 | 24.7% | 662 | 37.5% |
| `greedy` | temperature 0 | 428 | 10.7% | 214,493 | 10.0% | 501 | 18.9% |
| `card-instruct` | the model card's: temperature 0.7, top-p 0.8, top-k 20 | 415 | 10.4% | 201,533 | 9.4% | 486 | 21.0% |

Two sets are held out. Eval is 599 other prompts of the same six sources, written under the four settings: 1,654
rollouts and 851,887 tokens. Transfer is 200 CNN/DailyMail articles with an instruction to summarise them, a seventh
source that training never sees: 544 rollouts and 158,460 tokens. The sizes of the learning curve are the first 500,
1,000 and 2,000 train rollouts (section 7).

## 2. The gate

G3 (a) reads the primary score: tokens per pass at 4 drafted tokens, τ(4), averaged over rule G on greedy text and
rule A at the mesh's default sampler, for the tuned draft against the stock draft on the same rollouts. Tuned is the
checkpoint the sweep chose, `mix-lr2e-06/ckpt-000475`: the rate 2e-6 at the end of its first epoch.

| | rollouts | stock, τ(4) | tuned, τ(4) | gain | first pilot | gate |
|---|---|---|---|---|---|---|
| eval | 1,198 | 2.717 | 2.768 | +1.85% [1.70, 2.00] | +1.42% [1.26, 1.59] | +10% |
| transfer | 400 | 2.674 | 2.699 | +0.95% [0.62, 1.28] | +0.44% [0.07, 0.79] | +5% |

Brackets are 95% intervals from resampling rollouts 2,000 times, with both drafts scored on the same ones. **The gate
fails on both splits**, by about the same distance as before.

Three checks on that figure:

- **Choosing did not flatter it.** 800 of the 1,198 eval rollouts scored every checkpoint of every configuration. On
  those the chosen checkpoint gains +1.79% [1.61, 1.97]; on the 398 that chose nothing, +1.98% [1.72, 2.26].
- **The stock draft scores what it scored in the first pilot.** Its replay here and its replay in run flash-1, on
  another GPU, differ by +0.01% [−0.03, 0.04] on eval and −0.04% [−0.11, 0.03] on transfer. So the two pilots'
  checkpoints can be set against each other directly.
- **Against the first pilot's checkpoint**, on the same rollouts, this one yields +0.43% [0.31, 0.55] more on eval
  and +0.47% [0.18, 0.73] more on transfer. That is what the changes of section 1.1 bought under rules G and A.

No other configuration changes the verdict. The highest primary gain on eval is the added rate's, +1.89% [1.74,
2.03], and the highest on transfer is `lk-served`'s, +1.29% [0.97, 1.64].

### 2.1 Against the ceiling

Rules G and A accept a proposal when the draft's top token is the token the target wrote, so the most any draft can
reach is in the recordings: the score of a draft that always proposes the target's own top token (the review's
section 1.1).

| eval, γ = 4 | stock | tuned | ceiling | distance closed | first pilot |
|---|---|---|---|---|---|
| greedy text, rule G | 2.803 | 2.860 | 4.980 | 2.6% | 2.0% |
| default sampler, rule A | 2.631 | 2.675 | 3.778 | 3.8% | 3.0% |
| card sampler, rule A | 2.817 | 2.870 | 4.367 | 3.4% | 2.1% |
| thinking mode, rule A | 2.445 | 2.586 | 3.575 | 12.5% | 12.7% |

On transfer the same four rows close 1.2%, 2.2%, 2.4% and 14.9%. On the primary score the ceiling is 4.379 on eval,
so the gate's +10% is 16.4% of the distance from the stock draft to a perfect one, and this checkpoint covers 3.0%
of it. On transfer the gate's +5% is 8.1% of the distance and the checkpoint covers 1.5%.

### 2.2 Token by token

Positions where the stock draft's proposal was refused and the tuned one's is accepted, and the reverse:

| eval | fixed | broke | net | first pilot: fixed, broke, net |
|---|---|---|---|---|
| greedy, G | 3.08% | 1.99% | +1.09 | 3.58%, 2.65%, +0.93 |
| default sampler, A | 2.95% | 1.98% | +0.97 | 3.41%, 2.61%, +0.81 |
| card sampler, A | 3.01% | 1.91% | +1.10 | 3.37%, 2.60%, +0.77 |
| thinking, A | 5.59% | 2.48% | +3.11 | 6.18%, 3.00%, +3.18 |

The new recipe changes the draft's top token at fewer positions, 5.1 in 100 on greedy text against 6.2, and breaks a
quarter fewer. The net is 0.16 to 0.33 points higher on ordinary text and level on thinking text. It is the first
pilot's trade at a better ratio, not a different one: five positions change to gain one.

## 3. The learning rate

Each rate's kept checkpoint on the 800 selection rollouts, against the stock draft there:

| rate | kept step | primary | under C | held-out KL | held-out TV | top token agrees, points | fixed | broken |
|---|---|---|---|---|---|---|---|---|
| 1e-6, added | 760 | +1.77% | +2.69% | −3.9% | −7.4% | +1.07 | 2.84% | 1.83% |
| 2e-6, chosen | 475 | +1.79% | +2.51% | −4.5% | −6.4% | +1.07 | 2.98% | 1.98% |
| 4e-6 | 855 | +1.53% | +2.70% | −2.2% | −8.2% | +0.97 | 3.32% | 2.41% |
| 8e-6 | 952 | +0.95% | +2.23% | −0.1% | −7.7% | +0.67 | 3.69% | 3.05% |
| 1.6e-5 | 952 | −0.42% | +0.76% | +4.1% | −5.3% | +0.01 | 4.11% | 4.11% |

**The best rate is 2e-6, and the result is flat below it.** The kit's four rates order as the first pilot's three
did, the lower the better, and the best of them was again the lowest. One more run below it, at 1e-6, ends 0.02
points under it. That is a tie: another order of the data moves a rate's best checkpoint by 0.01 to 0.04 points
(section 4.2). Above 2e-6 the score falls by 0.27 points at 4e-6, another 0.58 at 8e-6 and another 1.37 at 1.6e-5,
where the draft ends below stock.

The kept checkpoints replayed over all 1,198 eval rollouts say the same, with intervals:

| rate | primary, over stock | against the chosen | read under C, over stock | against the chosen | transfer, primary |
|---|---|---|---|---|---|
| 1e-6 | +1.89% [1.74, 2.03] | +0.03% [−0.05, 0.11] | +2.75% [2.62, 2.88] | +0.18% [0.12, 0.24] | +1.03% [0.72, 1.35] |
| 2e-6 | +1.85% [1.70, 2.00] | | +2.57% [2.42, 2.70] | | +0.95% [0.62, 1.28] |
| 4e-6 | +1.57% [1.41, 1.74] | −0.28% [−0.38, −0.17] | +2.74% [2.58, 2.89] | +0.17% [0.08, 0.25] | +0.74% [0.40, 1.08] |
| 8e-6 | +1.03% [0.84, 1.21] | −0.81% [−0.94, −0.67] | +2.28% [2.11, 2.46] | −0.28% [−0.39, −0.16] | +0.15% [−0.20, 0.49] |
| 1.6e-5 | −0.40% [−0.61, −0.18] | −2.21% [−2.38, −2.04] | +0.79% [0.59, 0.98] | −1.74% [−1.88, −1.59] | −1.03% [−1.43, −0.64] |

Under C the checkpoints of 1e-6 and 4e-6 read above the chosen one only because they were kept later in the run, at
steps 760 and 855 against 475. Section 6 says why that matters under C and not under G and A.

Every checkpoint on the selection rollouts, as primary gain over stock in percent, with the gain under rule C in
brackets:

| step | 1e-6 | 2e-6 | 4e-6 | 8e-6 | 1.6e-5 |
|---|---|---|---|---|---|
| 95 | +0.79 (+1.46) | +1.12 (+1.73) | +1.00 (+1.60) | +0.14 (+0.75) | −1.97 (−1.57) |
| 190 | +1.37 (+2.13) | +1.34 (+2.07) | +0.85 (+1.56) | −0.44 (+0.24) | −3.35 (−2.99) |
| 285 | +1.59 (+2.28) | +1.51 (+2.21) | +1.18 (+1.87) | −0.06 (+0.59) | −2.99 (−2.49) |
| 380 | +1.64 (+2.44) | +1.66 (+2.48) | +1.32 (+2.12) | +0.14 (+0.83) | −2.62 (−2.12) |
| 475 | +1.77 (+2.50) | +1.79 (+2.51) | +1.46 (+2.19) | +0.51 (+1.20) | −1.77 (−1.19) |
| 570 | +1.73 (+2.65) | +1.71 (+2.73) | +1.32 (+2.48) | +0.42 (+1.67) | −1.55 (−0.38) |
| 665 | +1.77 (+2.69) | +1.72 (+2.76) | +1.37 (+2.57) | +0.75 (+2.05) | −1.00 (+0.20) |
| 760 | +1.77 (+2.69) | +1.72 (+2.78) | +1.49 (+2.68) | +0.89 (+2.16) | −0.66 (+0.59) |
| 855 | +1.76 (+2.70) | +1.74 (+2.80) | +1.53 (+2.70) | +0.92 (+2.22) | −0.48 (+0.74) |
| 952 | +1.76 (+2.70) | +1.75 (+2.80) | +1.51 (+2.69) | +0.95 (+2.23) | −0.42 (+0.76) |

- **Half the step, the same draft.** The 1e-6 run starts slower, +0.79% at step 95 against +1.12%. From step 285 to
  the end of the first epoch its held-out KL and total variation are within 0.002 of the 2e-6 run's: 0.7908 and
  0.2892 at step 285 against 0.7908 and 0.2894. Nothing here says a rate lower still would find more.
- **A rate too high costs the whole first epoch.** At 1.6e-5 the draft is below stock at every checkpoint, −3.35% at
  step 190, and recovers only as the rate decays. It ends with 4.1% more KL than stock and 5.3% less total
  variation, sharper and wrong more often: 4.11% of positions fixed and 4.11% broken. At 8e-6 it dips under stock at
  steps 190 and 285 and ends at +0.95%.
- **The first pilot's best rate was already close.** By the square-root rule the review used, its 1e-5 at 35,600
  positions a step is 3.5e-6 at the present step, between the 2e-6 and 4e-6 here. Going lower than that was worth
  0.27 points.

## 4. What each arm settled

Each arm changes one thing, so its kept checkpoint is set against the configuration it changes, on the same
rollouts: all 1,198 greedy and default-sampler eval rollouts, under the primary score and with the default sampler
read under rule C. That configuration is the chosen one, except for the second order of the data at 4e-6, which is
set against the first order at 4e-6.

| arm | kept step | primary, over stock | against what it changes | read under C, over stock | against what it changes | thinking text under C, against what it changes |
|---|---|---|---|---|---|---|
| embedding table trained | 475 | +1.85% [1.69, 1.99] | −0.01% [−0.04, 0.02] | +2.56% [2.43, 2.69] | 0.00% [−0.03, 0.02] | +0.04% [0.03, 0.06] |
| another order of the data, 2e-6 | 855 | +1.84% [1.69, 1.99] | −0.01% [−0.10, 0.08] | +2.81% [2.67, 2.95] | +0.24% [0.16, 0.31] | +0.87% [0.81, 0.94] |
| another order of the data, 4e-6 | 950 | +1.61% [1.43, 1.77] | +0.03% [−0.05, 0.11] | +2.72% [2.56, 2.86] | −0.02% [−0.08, 0.04] | −0.04% [−0.08, 0.01] |
| `kl-served` | 760 | +1.63% [1.47, 1.77] | −0.22% [−0.30, −0.13] | +2.13% [2.00, 2.27] | −0.42% [−0.49, −0.36] | −0.30% [−0.37, −0.23] |
| `lk-served` | 950 | +1.84% [1.68, 1.99] | −0.01% [−0.10, 0.07] | +3.49% [3.35, 3.64] | +0.90% [0.82, 0.98] | +2.22% [2.13, 2.32] |
| loss on 40% of positions | 950 | +1.87% [1.71, 2.01] | +0.01% [−0.04, 0.06] | +2.59% [2.46, 2.73] | +0.02% [−0.01, 0.06] | +0.14% [0.11, 0.16] |

### 4.1 The embedding table: freezing it is free

With the table trained, the selection rollouts give +1.77% against +1.79%, the same kept step, and held-out KL and
total variation within 0.02 points (−4.49% and −6.45% against −4.47% and −6.43%). On all eval rollouts the two
checkpoints differ by −0.01% [−0.04, 0.02], and on transfer by +0.02% [−0.05, 0.09]. What training the table costs
is memory and time: the GPU held 24.6 GiB against 21.7 GiB, and training ran 5% slower, 2,608 loss positions a
second against 2,746. The review wrote that 24 GB is enough for this pilot. That holds for every configuration but
this one.

### 4.2 Another order of the data: the yardstick

On the selection rollouts:

| | first order | second order | difference |
|---|---|---|---|
| 2e-6, best checkpoint | +1.79% at step 475 | +1.78% at step 855 | 0.01 |
| 4e-6, best checkpoint | +1.53% at step 855 | +1.49% at step 950 | 0.04 |
| 2e-6, largest difference at one checkpoint | | | 0.12 primary, 0.13 under C |
| 4e-6, largest difference at one checkpoint | | | 0.14 primary, 0.18 under C |

Two runs that differ only in the order of their batches end within 0.04 points of each other and pass through
checkpoints up to 0.14 points apart. So on the selection rollouts a difference under about 0.1 points between two
configurations is not one, and which step a run keeps is not settled either: at 2e-6 the first order kept step 475
and the second step 855, for the same score. The step from 2e-6 to 4e-6, 0.27 points, is real: the 4e-6 run is
below the 2e-6 run at every checkpoint in both orders.

On all eval rollouts the two orders at 4e-6, kept at steps 855 and 950, differ by +0.03% [−0.05, 0.11] on the
primary score and −0.02% [−0.08, 0.04] under C. The two at 2e-6 are level on the primary score, −0.01% [−0.10,
0.08], and 0.24% apart under C, which is the 380 steps between their kept checkpoints and not the order (section 6).

### 4.3 A loss on the distribution the mesh draws from

The two losses of this arm are taken on what the mesh's sampler can draw: the target's top 20 at the rollout's
temperature, cut to its top-p mass, with the draft cut the same way. On greedy text that distribution is one token
and the loss is its cross-entropy. `kl-served` is KL alone. `lk-served` starts as KL and gives way to total variation
as the draft's acceptance rises. Both ran at 2e-6 and kept the checkpoint that scored best under rule C.

| over stock | chosen | `kl-served` | `lk-served` | first pilot |
|---|---|---|---|---|
| eval, primary (G, A) | +1.85% | +1.63% | +1.84% | +1.42% |
| eval, default sampler read under C | +2.57% | +2.13% | +3.49% | +2.54% |
| transfer, primary | +0.95% | +0.69% | +1.29% | +0.44% |
| transfer, read under C | +1.80% | +1.23% | +3.28% | +1.67% |
| eval, default sampler alone, rule C | +3.2% | +2.5% | +5.2% | +3.6% |
| eval, default sampler alone, rule B | +3.2% | +2.5% | +6.0% | +4.0% |
| eval, thinking text, rule A | +5.8% | +5.8% | +6.1% | +5.9% |
| eval, thinking text, rule C | +8.1% | +7.8% | +10.5% | +9.3% |

- **`lk-served` is the best checkpoint of the run under every reading.** Against the chosen one it is level on eval
  under G and A, −0.01% [−0.10, 0.07], and better everywhere else: +0.34% [0.14, 0.55] on transfer under G and A,
  +0.90% [0.82, 0.98] on eval and +1.45% [1.27, 1.62] on transfer under C, and +2.22% [2.13, 2.32] on thinking text
  under C. Against the first pilot's checkpoint it is +0.42% [0.30, 0.53] on eval and +0.81% [0.56, 1.06] on transfer
  under G and A, and +0.94% [0.84, 1.03] and +1.57% [1.36, 1.78] under C.
- **Choosing did not flatter it either.** Under C it gains +3.44% on the 800 rollouts that chose its checkpoint and
  +3.61% [3.35, 3.88] on the 398 that chose nothing.
- **KL alone on the served distribution is worse than the standard loss**: −0.22% [−0.30, −0.13] on the primary
  score and −0.42% [−0.49, −0.36] under C. The part that pays is the total variation, as the work the review cites
  on sampled acceptance says.
- **What it does to the draft.** On the raw distribution that the kit logs, the top 40 and a tail, `lk-served` ends
  with 10.5% less total variation than stock and 0.8% more KL, where the standard loss ends with 8.0% less and 3.5%
  less. It gives up the tail the sampler never draws from. Its top token agrees with the target's at +1.09 points,
  as every other run's does.
- **Thinking text under rule C is the one cell of this run at the size of the gate**: +10.5% [10.0, 11.1] on eval
  and +12.1% [11.1, 13.1] on transfer.

### 4.4 Token selection: the lever for rules G and A did not move

The run that takes its loss on 40% of the positions scores +1.80% on the selection rollouts against +1.79% for the
full loss, and its top token agrees with the target's at +1.09 points against +1.07. On all eval rollouts it
differs from the chosen checkpoint by +0.01% [−0.04, 0.06], and on transfer by +0.05% [−0.05, 0.16].

What selection does change is the sharpening of section 6. Through the second epoch its held-out KL keeps falling,
from −4.0% to −4.4% against stock, where the full loss gives back a point of it, and its total variation ends at
−6.6% against −8.0%. That is why it scores +2.55% under rule C, level with the full loss's first epoch and below its
last checkpoint (+2.80%). Selection keeps the draft from growing overconfident, and under rules G and A that is
worth nothing.

## 5. Where the gain is

Gain over the stock draft in tokens per pass at 4 drafted tokens, on eval, with 95% intervals:

| eval | chosen | `lk-served` | first pilot |
|---|---|---|---|
| greedy, rule G | +2.0% [1.8, 2.2] | +2.0% [1.7, 2.2] | +1.6% [1.3, 1.8] |
| default sampler, rule A | +1.7% [1.5, 1.9] | +1.7% [1.5, 1.9] | +1.3% [1.0, 1.5] |
| default sampler, rule B | +3.2% [3.1, 3.4] | +6.0% [5.8, 6.2] | +4.0% [3.8, 4.2] |
| default sampler, rule C | +3.2% [3.0, 3.3] | +5.2% [5.0, 5.4] | +3.6% [3.4, 3.8] |
| card sampler, rule A | +1.9% [1.5, 2.2] | +1.6% [1.3, 1.9] | +1.2% [0.7, 1.6] |
| card sampler, rule B | +2.3% [2.1, 2.6] | +3.4% [3.1, 3.7] | +2.4% [2.1, 2.7] |
| card sampler, rule C | +2.3% [2.1, 2.6] | +3.0% [2.7, 3.3] | +2.2% [1.9, 2.5] |
| thinking, rule A | +5.8% [5.2, 6.3] | +6.1% [5.5, 6.6] | +5.9% [5.3, 6.4] |
| thinking, rule B | +6.8% [6.4, 7.3] | +10.0% [9.5, 10.5] | +8.2% [7.7, 8.6] |
| thinking, rule C | +8.1% [7.6, 8.7] | +10.5% [10.0, 11.1] | +9.3% [8.7, 10.0] |

On transfer:

| transfer | chosen | `lk-served` | first pilot |
|---|---|---|---|
| greedy, rule G | +1.0% | +1.3% | +0.3% |
| default sampler, rule A | +0.9% | +1.3% | +0.6% |
| default sampler, rule B | +2.7% | +6.3% | +3.5% |
| default sampler, rule C | +2.7% | +5.4% | +3.2% |
| card sampler, rule A | +1.4% | +1.6% | +0.6% |
| card sampler, rule B | +2.3% | +3.8% | +2.2% |
| card sampler, rule C | +2.0% | +3.1% | +1.7% |
| thinking, rule A | +7.0% | +7.3% | +6.9% |
| thinking, rule B | +8.0% | +11.7% | +9.3% |
| thinking, rule C | +9.1% | +12.1% | +10.3% |

Two things to read from them. Under rules G and A the two checkpoints of this run are within half a point of each
other in every row, and at most a point above the first pilot's: nothing done since the first pilot changed what a
top-token rule sees by more than that. Under rules B and C the chosen checkpoint is below the first pilot's, because
it is kept at the end of its first epoch and the first pilot's ran three, and `lk-served` is above both.

### 5.1 Rule A against rule C, in tokens per pass

The gains above are each against the stock draft under the same rule. The rules start from different places:

| eval, τ(4) | stock | chosen | `lk-served` |
|---|---|---|---|
| default sampler, rule A | 2.631 | 2.675 | 2.676 |
| default sampler, rule C | 2.553 | 2.633 | 2.685 |
| card sampler, rule A | 2.817 | 2.870 | 2.863 |
| card sampler, rule C | 2.781 | 2.846 | 2.864 |
| thinking, rule A | 2.445 | 2.586 | 2.593 |
| thinking, rule C | 2.407 | 2.603 | 2.660 |

With the stock draft, rule C yields 3.0% fewer tokens per pass than rule A on the default sampler and 1.6% fewer on
thinking text. With `lk-served` it yields 0.3% more on the default sampler and 2.6% more on thinking text; on
transfer, 1.6% and 1.5% more. So what the rule decision is worth depends on the draft: rule C costs tokens with the
stock draft and pays only with a draft trained for it.

Against the stock draft under rule A, which is what the mesh has today:

| | default sampler | thinking text |
|---|---|---|
| `lk-served` under rule A, eval | +1.7% | +6.1% |
| `lk-served` under rule C, eval | +2.0% | +8.8% |
| `lk-served` under rule A, transfer | +1.3% | +7.3% |
| `lk-served` under rule C, transfer | +2.9% | +8.9% |

### 5.2 Thinking text

Thinking text is 25% of the training tokens and is not in the primary score. It still holds most of the gain: +5.8%
under rule A for the chosen checkpoint, 12.5% of the distance to its ceiling, against 2.6 to 3.8% of the distance on
ordinary text. Under rule A the new recipe did not move it: the chosen checkpoint and the first pilot's differ by
−0.08% [−0.29, 0.14] there. Section 7 shows that it is learned early and has stopped growing with data.

## 6. The second pass over the data

Every run shows a step between its fifth and sixth checkpoints, where the second epoch begins (step 477). The chosen
configuration on the 800 selection rollouts, against the stock draft there:

| step | primary | under C | held-out KL | held-out TV | top token agrees, points |
|---|---|---|---|---|---|
| 95 | +1.12% | +1.73% | −2.5% | −5.1% | +0.69 |
| 190 | +1.34% | +2.07% | −3.2% | −5.9% | +0.84 |
| 285 | +1.51% | +2.21% | −3.8% | −6.1% | +0.92 |
| 380 | +1.66% | +2.48% | −3.9% | −6.7% | +1.01 |
| 475, kept | +1.79% | +2.51% | −4.5% | −6.4% | +1.07 |
| 570 | +1.71% | +2.73% | −3.3% | −7.7% | +1.04 |
| 665 | +1.72% | +2.76% | −3.4% | −7.8% | +1.05 |
| 760 | +1.72% | +2.78% | −3.5% | −7.9% | +1.07 |
| 855 | +1.74% | +2.80% | −3.5% | −8.0% | +1.07 |
| 952, last | +1.75% | +2.80% | −3.5% | −8.0% | +1.08 |

In the first 95 steps of the second pass KL gives back a quarter of what the first pass gained, total variation
falls another 1.3 points, and the top token stops moving. This is the sharpening the review described in its section
1.3: more mass on the draft's existing first choice, which lowers total variation where that choice was right and
raises KL where it was wrong. Rule C reads it as a gain, 0.2 points at once and 0.3 by the end of the run. Rules G
and A read nothing.

The training loss shows the same from the other side. Half KL and half total variation, it can be taken on the
selection rollouts from the two columns above:

| rate | training loss, first epoch | second epoch | change | the same loss on unseen text: stock | end of the first epoch | last step |
|---|---|---|---|---|---|---|
| 1e-6 | 0.561 | 0.516 | −8.0% | 0.565 | 0.537 | 0.537 |
| 2e-6 | 0.557 | 0.482 | −13.6% | 0.565 | 0.537 | 0.539 |
| 4e-6 | 0.559 | 0.439 | −21.4% | 0.565 | 0.541 | 0.543 |
| 8e-6 | 0.572 | 0.401 | −29.9% | 0.565 | 0.555 | 0.553 |
| 1.6e-5 | 0.608 | 0.389 | −36.0% | 0.565 | 0.591 | 0.574 |

At the chosen rate the second pass lowered the loss by 13.6% on the text it repeated and left it where it was on
text it had not seen. Higher rates memorise faster, as they did in the first pilot. Within the first epoch, where
every batch is new, the loss at 2e-6 went from 0.571 in its first half to 0.543 in its second: that 5% is the
learning, and it matches the 5.0% on the selection rollouts.

So two epochs is one epoch too many for rules G and A and about right for rule C. The sweep kept step 475 at 2e-6 by
0.05 points of primary score over the last checkpoint, which is less than the 0.12 points that another order of the
data moves that checkpoint (section 4.2). The other order kept step 855, and on all eval rollouts that later
checkpoint is level with the chosen one on the primary score, −0.01% [−0.10, 0.08], and better under rule C by
+0.24% [0.16, 0.31] on eval, +0.40% [0.24, 0.56] on transfer and +0.87% [0.81, 0.94] on thinking text.

## 7. The learning curve

The chosen configuration ran on the first eighth, quarter and half of the train rollouts, each for the 952 steps of
the full run, so the curve measures data and not steps. Each size has the whole's mix of profiles: thinking text is
23 to 25% of its tokens and the default sampler 56 to 58%.

| share | train tokens | passes in 952 steps | kept step | eval, primary | against the size below | eval, read under C | transfer, primary | best held-out KL, at step | last step: primary, held-out KL |
|---|---|---|---|---|---|---|---|---|---|
| 1/8 | 280,107 | 15.6 | 95 | +1.21% [1.06, 1.35] | | +2.06% | +0.26% [−0.05, 0.58] | −1.8%, 95 | −3.05%, +23.7% |
| 1/4 | 554,446 | 7.7 | 190 | +1.20% [1.04, 1.35] | −0.01% [−0.11, 0.10] | +2.18% | +0.60% [0.28, 0.93] | −2.4%, 95 | −0.87%, +10.8% |
| 1/2 | 1,068,445 | 4.0 | 475 | +1.52% [1.37, 1.66] | +0.32% [0.22, 0.42] | +2.52% | +0.76% [0.45, 1.09] | −3.1%, 190 | +0.92%, +1.1% |
| all | 2,139,524 | 2.0 | 475 | +1.85% [1.70, 2.00] | +0.33% [0.24, 0.43] | +2.57% | +0.95% [0.62, 1.28] | −4.5%, 475 | +1.75%, −3.5% |

**On τ(4) the three doublings added −0.01%, +0.32% and +0.33%** on all eval rollouts, each size against the size
below it on the same rollouts. The kit's own figures, from the selection rollouts, are 0.01%, 0.32% and 0.32%, and
its rule for G3 (c) therefore suggests no more data: `suggested_tokens` is the present 2,139,524. On transfer the
doublings added +0.34% [0.12, 0.56], +0.17% [−0.04, 0.39] and +0.19% [−0.04, 0.39].

**On held-out loss** the best KL a size reaches goes −1.8%, −2.4%, −3.1%, −4.5%: 0.6, 0.6 and 1.4 points a
doubling. The top token's best agreement goes +0.70, +0.74, +0.91, +1.08 points.

Three more readings of the same runs:

- **Small sets show their limit as early overfitting, as the review said they would.** The eighth is best at its
  first checkpoint, after 1.6 passes, and ends 3.05% below stock with 23.7% more held-out KL. Its training loss is
  0.580 in its first pass and 0.153 in its last.
- **The same slope shows inside one run.** At step 475 the half-size run has seen its text twice and the full run
  has seen twice the text once, at the same rate: +1.47% against +1.79% on the selection rollouts. Within the full
  run's first pass, each doubling of the text seen so far added 0.22 and 0.32 points (steps 95, 190, 380).
- **Thinking text is learned early and has stopped.** Under rule A the four sizes gain +4.0%, +4.9%, +5.7% and
  +5.8% on thinking text: 4.0 of the 5.8 points come with the first eighth of the data, which holds 65,000 thinking
  tokens, and the last doubling adds +0.04% [−0.16, 0.26]. Greedy text goes +1.2%, +1.3%, +1.6%, +2.0% and the
  default sampler +1.2%, +1.1%, +1.4%, +1.7%: ordinary text is still rising, by 0.3 to 0.4 points a doubling.

**What it says about the full size and its price.** At 0.32% a doubling, the 4M more tokens of the review's teacher
part are 1.5 doublings and half a percent; the review priced them at about $20, so about $40 a percent, and each
later percent costs more than the one before, because each doubling costs twice the last. The plan's default full
run of 20M tokens is 3.2 doublings and about 1%, the figure the first pilot's README drew from its coarser curve.
The 1.02B tokens of NVIDIA's recipe are 8.9 doublings: 2.9%, if a slope measured over three doublings held for
nine, which nothing here can show.

**Ten times the data.** 21.4M tokens are 3.3 doublings from here. Two slopes bound the projection: the mean of the
last two doublings, 0.32%, and a line through all four sizes, 0.23% a doubling.

| | stock draft | now, 2.14M tokens | ten times, 21.4M tokens, projected | gate |
|---|---|---|---|---|
| tokens per pass, eval | 2.717 | 2.768 | 2.789 to 2.798 | 2.989 |
| gain on eval | | +1.85% | +2.63% to +2.96% | +10% |
| gain on transfer | | +0.95% | +1.54% to +1.72% | +5% |
| gain on eval, read under rule C | | +2.57% | +3.21% | |
| speed against no draft | 1.89× | 1.92× | 1.94× | 1.2× |

The projection reaches past the measurements in two ways. No size above 2.14M tokens was trained, and the slope
rests on three doublings of which the first added nothing. And every size ran 952 steps, which read 4.27M tokens:
21.4M tokens take five times the steps to be read once, and no run here had more steps on fresh text. The nearest
evidence agrees with the slope: inside the full run's first pass each doubling of the text seen added 0.22 and 0.32
points (above).

Recording the other 19.3M tokens is 36 hours of the first pilot's teacher, about $67 at the review's price for
recording and before bring-up. The train manifest already holds the prompts: 47,986 lines, of which 4,000 are
recorded. At the steeper slope the gate's +10% is 24 doublings from the present size. `lk-served` ran only on the
full set and has no curve, so the best checkpoint of the run cannot be projected this way.

## 8. Speed on the ring

No ring was rented. The projection takes what run flash-1 measured on its four V100s: a pass of 1 to 10 rows took
93.4 to 154.7 ms, a draft step 4.38 ms, and without a draft the ring wrote 10.57 tokens/s. Tokens per second are τ(γ)
over the time of a pass of γ + 1 rows plus γ draft steps, at the γ that gives the most. Rollback is taken as free,
and the mesh cannot speculate yet, so this is a projection and not a measurement.

| tokens/s, and × the no-draft speed | stock | chosen | `lk-served` |
|---|---|---|---|
| greedy text, rule G | 20.57, 1.95× | 20.99, 1.99× | 20.97, 1.99× |
| default sampler, rule A | 19.31, 1.83× | 19.63, 1.86× | 19.64, 1.86× |
| default sampler, rule C | 18.73, 1.77× | 19.32, 1.83× | 19.70, 1.86× |
| thinking, rule A | 17.94, 1.70× | 18.98, 1.80× | 19.03, 1.80× |
| thinking, rule C | 17.69, 1.67× | 19.10, 1.81× | 19.52, 1.85× |

Every cell is at 4 drafted tokens but the stock draft's on thinking text under C, which is at 3.

G3 (b) averages the first two rows: **1.92× the no-draft speed for the chosen checkpoint, where the gate wants 1.2×.
It passes**, as it did in the first pilot at 1.91×, and as the stock draft does alone at 1.89×. The fine-tune is
worth 1.9% of projected speed there. `lk-served` projects to the same 1.92×.

## 9. Cost, time and memory

| | hours | rented time |
|---|---|---|
| the work: the sweep, the added rate, the replays | 10.0 | $4.16 |
| idle, from the last replay to the release | 7.6 | $3.16 |
| rented | 17.6 | $7.32 |

Disk and traffic are billed apart and are not in the run's files. The offer listed traffic at $0.007 a GB out, which
is about $0.30 for the 43 GB that came home.

**The idle hours.** The last replay ended at 23:54. At 23:58 I sent the command that fetches the GPU's log and
starts the release. It needed an approval in this session, a safety check on the command, and waited for one until
07:28. The pull, the checksums and the destroy then took two minutes. The kit has `infra/release.sh` for this: left
running on this Mac it pulls, verifies and destroys as soon as the pilot's last line appears. I ran the release by
hand after the replays instead, and that is what let it wait on an approval. A release left running from the start
would have ended the rental at about midnight for $4.2. The run was approved at an expected $5 with a stop at $8;
it ended at $7.32 of rented time.

**One configuration** took 37 minutes and about $0.27: 26 minutes of training at 2,693 loss positions a second and
11 evaluations of 61 seconds. The review had estimated 40 minutes and $0.25. A replay of a checkpoint over all 2,198
rollouts took a little over 3 minutes.

**The GPU** was busy 96% of the ten hours and drew 212 W on average. As `nvidia-smi` saw it every 30 seconds, it
held at most 21.7 GiB with the embedding table frozen and 24.6 GiB once one configuration had trained it.

**The files** are 172 and 43.0 GB in `runs/flash-2`, which is a link to the external SSD: 14 kept checkpoints of
3 GB each in float32, every configuration's log, 15 replays and the rollouts.

## 10. Not done

- **Nothing was recorded.** The teacher part of the review's second pilot is untouched: 4M more train tokens, a
  300-prompt test split, and a curve on 0.7M, 2M and 6M tokens. The curve here stops at the 2.14M tokens that exist;
  section 7 says what the rest would buy at the measured slope.
- **No fresh test split.** The gate's figure is from eval rollouts, 800 of which chose checkpoints. The 398 that
  chose nothing agree with it (section 2).
- **No GGUF.** Every replay runs the float32 checkpoint with PyTorch on the trainer's GPU. The mesh would run a
  Q4_K_M file, whose top token differs from the full-precision one at 9 to 10% of positions (the review's section
  3.6). Whether a gain of one position in a hundred survives that is still not measured.
- **No ring.** The projection of section 8 uses the first pilot's pass times, and the mesh cannot speculate yet.
- **No level 2.** The target's own MTP head and the stock Qwen3.5-2B as a draft, the two measurements the review says
  bound what training has to beat, were not run.
- **The four checks of the review's section 6** on the first pilot's checkpoints were not run. Two of them are
  answered on this run's own checkpoints: held-out KL for each size of data (section 7) and the embedding table
  (section 4.1).
- **Selection is still on τ(4)**, not on a held-out loss (the review's section 3.7), and no weights were averaged.
- **The draft's calibration was not measured.** The review found the first pilot's draft overconfident; here the
  sharpening is seen only through KL and total variation.
- **The acceptance rule is still open.** It is the first item of the review's list and it is yours. This run was
  scored under both readings so that either answer has its numbers.

## 11. How each number was made

[`analysis.py`](analysis.py) makes every figure of this report and of the page, from the repository root:

```sh
uv run python reports/flash-2/analysis.py
```

It reads `runs/flash-2/trainer` (each configuration's `result.json`, `config.json` and `metrics.jsonl`, each replay's
`accept.parquet` and `tau.csv`, the rollouts), `runs/flash-2/manifest/offers.jsonl`, `runs/flash-2/gpu.csv`, the
ring times of `runs/flash-1/mesh` and the first pilot's two replays in `runs/flash-1/trainer/replay`. It writes
[`data.json`](data.json), which holds everything, and `page/data/*.json`, the page's datasets, each with this script
as its note of origin. It changes nothing under `runs/` but `runs/flash-2/mesh/project.*`, which `draftkit project`
writes.

| in `data.json` | what it holds |
|---|---|
| `configs`, `summary`, `sweep` | every configuration's settings, every checkpoint's row on the selection rollouts, the training log in fortieths of the run, the kit's `sweep.json` |
| `primary` | the primary score of every replayed checkpoint against the stock draft: eval, transfer, the 800 eval rollouts that chose and the 398 that did not, under rules A, B and C, with the ceiling under A |
| `gains` | the same by profile and rule, with the ceiling, the share of the distance closed and the positions fixed and broken under G and A |
| `versus` | one checkpoint against another on the same rollouts: every arm against the chosen one, a second order of the data against the first, each size of data against the size below it, this run's stock replay against the first pilot's, and this run's checkpoints against the first pilot's |
| `curve_mix` | each size of the learning curve by profile |
| `trainset`, `heldout` | the train rollouts by prompt source and sampler setting, with those that ran into the limit, and the train manifest's size; the eval and transfer rollouts by profile |
| `tenfold` | the learning curve carried to ten times the train tokens |
| `projection` | every replayed checkpoint on the first pilot's ring times (`draftkit project`) |
| `flash1` | the first pilot's gains on the same rollouts, from its own replays |
| `machines` | the rental, when the work ended, the idle hours, the files that came home, the GPU's memory and load |

**Gains.** τ(4) of a set of rollouts is the tokens a draft can win, all but each rollout's first, over the expected
passes at 4 drafted tokens. A gain is one draft's τ(4) over another's on the same rollouts, less one. The primary
score averages its two parts, greedy text under G and the default sampler under A. An interval is the 2.5th to
97.5th percentile over 2,000 resamples of the rollouts, drawn within each part, the same draw for both drafts.

**The ceiling** is the replay of a draft that proposes the target's recorded top token at every position.

**The projection to ten times the data.** With r the chosen configuration's τ(4) over the stock draft's at the
present size, the projected ratio is r × (1 + s)^log2(10) for two slopes s. One is the mean of the last two
doublings, each a size against the size below it on the same rollouts. The other is the slope of a least-squares
line through log2 r of the four sizes against log2 of their tokens. Tokens per pass and the speed of G3 (b) are
scaled by the same ratio, which holds while the best draft length stays at 4. The hours and price of recording
scale the review's 7.4 hours and $14 for 4M tokens. The doublings to the gate are log(1.10 / r) over log(1 + s).

**Selection rollouts** are the first 400 greedy and the first 400 default-sampler eval rollouts in shard order, as
`draftkit/train.py` takes them.

**Outside the kit's sweep.** [`extras.sh`](extras.sh), a copy of `runs/flash-2/trainer/extras.sh`, ran after
`infra/pilot.sh trainer` and did two things through the kit's own commands: the rate 1e-6, below the sweep's lowest
(`draftkit train --sweep pilot` on a copy of `configs/train.yaml` whose sweep is that rate alone, in
`trainer/train-below/`), and `draftkit replay` of every configuration's kept checkpoint. The sweep itself replays
only its chosen checkpoint in full.

**Checks.** This run's stock replay against the first pilot's (section 2). The first pilot's gains, computed here
from its replays, are the README's: +1.42% on eval and +0.44% on transfer. The trainer's copy of the rollouts
equals the teacher's manifest of run flash-1 by sha256. The machine's 172 files matched its own manifest by sha256
before it was destroyed (`infra/collect.sh verify flash-2 trainer`).

The page's source is [`page/index.html`](page/index.html). Its numbers are the datasets, and each one shows under
Sources this script as it was when the dataset was written.
