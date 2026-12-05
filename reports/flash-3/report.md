# Run flash-3: the third pilot

Written 2026-12-04 from the raw files of `runs/flash-3`. This is the pilot that [`plan.md`](plan.md) sets out. A
rented teacher recorded 20.07M train tokens over 24 kinds of text, where flash-1 had 2.14M over six. Two rented GPUs
then trained eight arms on them and replayed each over five held-out sets, and the final weights were exported and
replayed at home as the files the mesh would load. The teacher ran 18.6 hours for $42.35 and the two trainers 5.4
and 6.0 hours for $8.14: $50.49 in all, where the plan had about $58, inside both of your stops (section 10). Every
figure is written by [`analysis.py`](analysis.py) from the run's files (section 12). The same figures are on the
page [Flash-3 Pilot Outcome](https://claude.ai/artifact/VEiMuNez6jmVwEnXKzLhD6).

## The short version

**Breadth pays, the gain survives the file that ships, and depth does not pay. G3 (a) fails, as the plan said it
would.** The final draft yields 2.30% more tokens per pass than the stock draft on the new test set (95% interval
2.07 to 2.53), 2.63% more on flash-1's eval (2.36 to 2.90) and 1.99% more on flash-1's transfer set (1.65 to 2.31).
The gate wants 10% and 5%. Flash-2's checkpoint has 1.11%, 2.01% and 1.29% on the same rollouts.

1. **Ten times the text bought what the slope promised.** Against flash-2's checkpoint the final draft yields
   1.17% more on test (0.98 to 1.36), 1.48% more on the new eval (1.23 to 1.76), 0.60% more on flash-1's eval
   (0.41 to 0.80) and 0.68% more on its transfer set (0.40 to 0.95). The plan projected +2.1 to +2.9% over stock
   on the old eval and +1.7 to +2.6% on the new kinds; it came to +2.63% and +2.51%. Thinking text gains 7.9% on
   test under rule A (7.0 to 8.8), where flash-2's checkpoint gains 5.5%.
2. **Breadth pays where a kind of text is unlike the old six.** At equal tokens, 7.93M, the arm trained on all 24
   kinds yields 0.73% more than the arm trained on the old six on the new eval (0.53 to 0.94); the plan asked for
   0.5. On test, where three rollouts in ten are of the old kinds, it is +0.33% (0.17 to 0.51). On flash-1's eval,
   which is the old six's own, it is 0.38% behind (−0.57 to −0.18). By kind the lead is +7.1% on rewriting, +3.5%
   on SQL, +3.0% on summaries of bills, +3.0% on answers under a format constraint and +2.3% on tool calls. Chat,
   code and creative writing are within half a point, and GSM8K loses 0.9%.
3. **Depth does not pay.** Every token against 7.93M of them, all 24 kinds in both, is 1.49 doublings: +0.51% on
   test (0.37 to 0.65), which is 0.34 points a doubling (0.25 to 0.44). The plan asked for more than 0.5. Flash-2
   measured 0.32 on a tenth of the text. The same slope accounts for what breadth cost the old kinds and for what
   thinking text cost ordinary text (sections 3 and 5.4). At this slope another 20M tokens, about $40 of teacher,
   would add about a third of a point.
4. **The gain survives the file, and eight bits would add a point to it.** As the kit's 4-bit export the final
   draft yields 2.54% more than the file the mesh loads today on test (2.31 to 2.78), 2.72% more on flash-1's eval
   and 2.45% more on its transfer set. File against file of the same kind the gain is 2.29%, where the float32
   weights have 2.30%. As a Q8_0 file it is 3.57%, 3.93% and 3.11% above today's file: eight bits lose nothing
   and four cost 1.0 to 1.2%.
5. **The loss, the rate and the average of the weights moved nothing.** The standard loss against `lk-served`:
   −0.07% on test (−0.17 to 0.03). Half the rate and twice the rate: −0.10% and −0.04%. The loss aimed at the
   target's top token, on half the tokens: +1.94% over stock, which is what the base loss has at that many tokens.
   The averaged weights against the last step's: −0.01% (−0.03 to 0.02).
6. **Thinking text is learned from thinking text.** The arm that left it out, with the same number of tokens,
   gains 1.35% on thinking text where the arm that kept it gains 6.88%. Ordinary text is 0.23% better for the
   tokens it got in exchange (0.08 to 0.38).
7. **Rule C still adds to training.** On the default sampler, rule C with the final draft drawn at a temperature of
   0.6 yields 5.74% more than today's mesh on test, where the rule alone gives 3.41% and training alone 2.00%. On
   thinking text the three figures are 13.9%, 3.4% and 7.9%.
8. **An untrained 2B is 8.5% above the 0.8B.** The stock Qwen3.5-2B yields 8.51% more tokens per pass than the
   stock 0.8B on test (8.11 to 8.92) and 8.84% more on flash-1's eval: more than three times what training has
   given the 0.8B. On thinking text the trained 0.8B is ahead of it, 7.9% against 5.8%. Whether the 2B is the
   faster draft depends on its time per token, which nobody has measured: against the final 0.8B it wins if its
   step on the head's card is under 6.4 ms, where the 0.8B's is 4.38 ms.

G3 (b) passes as before. On flash-1's ring times the final draft's 4-bit file projects to 1.96× the no-draft speed
on the new test set, where today's file projects to 1.91×.

**What this leaves.** The plan named three ends, and this is the first: breadth pays and the gain survives the file,
so the final checkpoint is the draft; depth does not pay, so no full run is priced. I would load its 4-bit export in
place of today's file, which is 2.5% more tokens per pass on ordinary text and 7.7% on thinking text for a file of
the same size, once a consumer in the mesh has loaded it; that load, and a few minutes of a ring, are what this
pilot could not do (section 11). I would record nothing more for this draft. What is larger than anything training
has given is outside training, and each needs the mesh: the 2B as the draft (+8.5% untrained, if its step is fast
enough), rule C (+3.4% alone), eight bits in place of four (+1.0%, if its step is under 4.7 ms). They are yours to
decide, with the items the plan left open (section 11).

**Two things to know about.** The second trainer stood idle for 40 minutes after it was ready, about $0.50: the
notice that it was ready reached this session late. And one rented machine, in Japan, never started: its host
failed to build the container, and it was removed after 24 minutes and replaced by one in Florida. At its price
those minutes are $0.21; by the account's credit it was billed little or nothing.

## 1. What ran

### 1.1 The recording

The teacher was two RTX PRO 6000 Blackwell (97 GB each) in Illinois at $2.2815 an hour, serving the Q4_K_M file
the mesh serves through llama.cpp at the pinned tag with the kit's patches, 96 requests in flight. It recorded 40
log-probabilities for every written token and at most 1,024 written tokens a reply, as flash-1's did. Times are
CET.

| | |
|---|---|
| 3 December, 21:10 | rented, on your word ($45, stop $55; the stop was set at $51.30, inside the credit) |
| 21:10 to 21:47 | image, llama.cpp, the model, G0, the calibration (301.8 tokens a second at 96 requests in flight; G2 passes), the continuity check |
| 21:47 to 22:59 | the held-out sets: eval, test, transfer |
| 22:59 to 15:34 on the 4th | train prompts in manifest order, 16.6 hours at 336 tokens a second, to the cap of 20M tokens |
| 15:34 to 15:44 | the release, by the background job: the last pull, 167 files checked against the machine's manifest, the machine destroyed |

Flash-1 recorded 150 tokens a second. The plan's section 4 has what changed: a patch to the server's log-prob
path, no prompt cache, and a machine with a faster core and two GPUs in place of four.

| | rollouts | written tokens | prompt tokens | ended by itself | at the limit of 1,024 |
|---|---|---|---|---|---|
| train | 33,250 | 20,065,933 | 12,080,360 | 22,314 | 10,936 |
| eval, the 18 new kinds | 1,321 | 743,449 | 562,045 | 954 | 367 |
| test, all 24 kinds | 899 | 486,718 | 305,905 | 650 | 249 |
| transfer, questions about a table | 400 | 99,259 | 311,468 | 388 | 12 |

The cap of 20M tokens came before the manifest's end: 33,250 of its 100,000 train lines were recorded. The
manifest is in a random order, so the third that was recorded has the mix of the whole. By sampler profile the
train tokens are 8.44M at the mesh's default sampler, 8.08M of thinking text, 1.79M greedy and 1.76M at the model
card's sampler for instruct use. By kind, with flash-1's six marked:

| kind | what it is | rollouts | written tokens | share |
|---|---|---|---|---|
| `ultrachat` (old) | synthetic chat | 2,367 | 1,737,502 | 8.7% |
| `wildchat_en` | real traffic, English | 2,107 | 1,512,797 | 7.5% |
| `wildchat_west` | real traffic: Spanish, French, Portuguese, Italian | 1,937 | 1,485,041 | 7.4% |
| `numinamath` | competition maths | 1,641 | 1,383,116 | 6.9% |
| `wildchat_east` | real traffic: Chinese, Japanese, Korean, Vietnamese | 1,992 | 1,362,254 | 6.8% |
| `wildchat_mid` | real traffic: Russian, German, Arabic, Turkish | 1,989 | 1,351,073 | 6.7% |
| `magicoder` (old) | coding problems | 2,322 | 1,325,767 | 6.6% |
| `oasst2` (old) | questions to an assistant, several languages | 1,659 | 1,230,691 | 6.1% |
| `agentinstruct_code` | code tasks: trace, debug, edit, explain | 1,476 | 1,208,647 | 6.0% |
| `nemotron_stem` | science questions, mostly multiple choice | 1,482 | 1,072,347 | 5.3% |
| `agentinstruct_creative` | creative and professional writing | 996 | 986,576 | 4.9% |
| `agentinstruct_logic` | logic puzzles | 816 | 708,345 | 3.5% |
| `agentinstruct_rc` | questions over a supplied text | 999 | 682,885 | 3.4% |
| `agentinstruct_edit` | editing a supplied text | 826 | 573,483 | 2.9% |
| `gsm8k` (old) | maths word problems | 1,699 | 541,572 | 2.7% |
| `aya` (old) | prompts in 67 languages | 979 | 521,931 | 2.6% |
| `billsum` | summarising a US bill | 844 | 469,254 | 2.3% |
| `systemchats` | chat under a system prompt | 954 | 465,415 | 2.3% |
| `dolly` (old) | instructions, some with a context | 1,021 | 428,763 | 2.1% |
| `nemotron_tool` | tool calls, the tools in the system message | 1,656 | 296,425 | 1.5% |
| `text_to_sql` | SQL from a schema and a question | 1,017 | 241,495 | 1.2% |
| `smol_constraints` | answers under a format constraint | 819 | 176,513 | 0.9% |
| `smol_rewrite` | rewriting under a system prompt | 851 | 167,083 | 0.8% |
| `rag12000` | answering from a document | 801 | 136,958 | 0.7% |

The six old kinds have 5.79M of the new tokens. With flash-1's 2.14M that is 7.93M: the plan's T, and the size of
arms 6, 7 and 8. All of it together is 22.21M. Sources, revisions and licences are in
[`data-sources.md`](data-sources.md); [`recording.py`](recording.py) counts the shards.

### 1.2 The recipe

Flash-2's, with the plan's changes (its section 5.1): one pass in place of two, `lk-served` as the base loss with
the standard loss as an arm, inputs of up to 4,096 tokens, a running average of the weights scored beside the last
step, and nothing chosen on eval. A step is about 4,400 loss positions; the rate warms up over 100 steps and follows
a cosine to zero; the embedding table is frozen. An arm keeps its last step and the average, and is scored at ten
points of its pass and at its end on three sets of selection rollouts: flash-1's 800, the selecting half of the new
eval, and thinking text.

Four checks ran on the trainers before any arm:

- **The gradient check the plan asked for.** One batch's gradients with Triton's default float mode against the
  `ieee` mode differ by 0.8 to 1.1% in size, with a cosine above 0.9999, and by the same amount for the gate
  parameters and for ordinary weights. So the mode is not the fault the plan guarded against: it would have shown on
  the gates alone. Every arm trained with `TRITON_F32_DEFAULT=ieee`. The plan said that if the two differed,
  flash-2's recipe would run once more on flash-1's data with the flag; a difference of this size and shape is
  rounding, and that run was not made.
- **A batch as three forwards is four times as fast.** Measured on the card for three minutes
  ([`step_timing.py`](step_timing.py)): 4,986 loss positions a second with a batch as three forwards of rollouts of
  similar length, at 1.92 input tokens per loss position, against 1,172 as one padded tensor at 3.0. Peak memory
  was 15.8 GiB either way.
- **The stock draft's rows reproduce.** On the selection rollouts it scores 2.7305 on flash-1's, as in flash-2,
  2.7866 on the new and 2.4479 on thinking text, on both trainers.
- **The trainer and this Mac agree.** The stock draft replayed over the new test set on the trainer and here:
  −0.01% apart (−0.02 to 0.01).

The convolution ran on its reference path, as in both earlier pilots: the kernel from the Hub was not installed.

### 1.3 The arms

T is 7.93M tokens. Minutes are an arm's training with its eleven evaluations, without the replays after it. The
last three columns are the arm's averaged weights at its last step on the three sets of selection rollouts,
against the stock draft, under rules G and A:

| arm | what changes | what it settles | train tokens | steps | minutes | flash-1's 800 | new eval, selecting half | thinking text |
|---|---|---|---|---|---|---|---|---|
| `a1-lk` | `lk-served` at 2e-6 | the reference | 22.21M | 5,033 | 79 | +2.34% | +2.41% | +7.69% |
| `a2-mix` | the standard loss | whether the two losses stay level | 22.21M | 5,033 | 71 | +2.23% | +2.28% | +7.57% |
| `a3-lk-lr1e-6` | 1e-6 | where the best rate is | 22.21M | 5,033 | 77 | +2.27% | +2.31% | +7.39% |
| `a4-lk-lr4e-6` | 4e-6 | | 22.21M | 5,033 | 74 | +2.21% | +2.23% | +7.81% |
| `a5-tvdce` | 0.9 total variation and 0.1 cross-entropy on the top token | a term aimed at the top token | 11.00M | 2,496 | 49 | +1.97% | +2.08% | +7.14% |
| `a6-nothink` | arm 8 without thinking text | what thinking text gives or costs ordinary text | 7.93M | 1,819 | 37 | +2.14% | +2.04% | +1.63% |
| `a7-old6` | the six old kinds only | breadth at equal tokens | 7.93M | 1,767 | 35 | +2.15% | +1.27% | +6.77% |
| `a8-all24` | all 24 kinds, a random draw of T tokens | | 7.93M | 1,797 | 38 | +1.88% | +1.95% | +6.92% |

The final draft is the best of arms 1 to 5 by the mean of the first two of those columns: arm 1 with 2.38%, where
arm 3 has 2.29%, arm 2 2.26%, arm 4 2.22% and arm 5 2.03%. Its averaged weights are what is exported. After each arm
its last step and its average were replayed over all five held-out sets under every rule, and arm 1's ten
checkpoints the same way: that is the learning curve of section 4. The baselines ran first on one trainer: the stock
draft and the stock Qwen3.5-2B over every held-out set.

### 1.4 The machines and the day

Two RTX 5090 (32 GB), in Texas at $0.751 an hour and in Florida at $0.658. Times are CET on 4 December.

| second trainer, Texas | |
|---|---|
| 16:00 | rented, sixteen minutes after the teacher's files were verified at home |
| 16:08 | ready |
| 16:47 to 17:00 | the rollouts sent, 5.5 GB, and the pilot started; the 40 minutes before are the idle time of the short version |
| 17:00 | the gradient check |
| 17:02 to 17:49 | arm 8 and its four replays |
| 17:49 to 19:09 | arm 2 |
| 19:09 to 19:54 | arm 6 |
| 19:54 to 21:18 | arm 4 |
| 21:18 to 21:24 | the release, by the background job: 273 files checked against the machine's manifest, the machine destroyed |

| first trainer, Florida | |
|---|---|
| 16:47 | a machine in Japan rented; it never started and was removed at 17:11 |
| 17:12 | rented |
| 17:24 | the gradient check |
| 17:26 to 17:40 | the baselines: the stock 0.8B and the stock 2B over the old and the new held-out sets |
| 17:40 to 19:08 | arm 1 and its four replays |
| 19:08 to 19:55 | arm 1's ten checkpoints, two replays each |
| 19:55 to 20:38 | arm 7 |
| 20:38 to 22:05 | arm 3 |
| 22:05 to 23:03 | arm 5 |
| 23:07 to 23:12 | the release, by the background job: 369 files checked against the machine's manifest, the machine destroyed |

At home, on this Mac: the final weights exported to bf16, Q8_0 and the kit's Q4_K_M and each replayed through
llama.cpp over the new test set and flash-1's eval and transfer sets, from 19:29 to 21:07.

## 2. The gate, and the final draft

The final draft is arm 1's averaged weights. Tokens per pass at 4 drafted tokens under rules G and A, against the
stock draft on the same rollouts, on the sets that chose nothing; the last two columns put flash-2's `lk-served`
checkpoint on the same rollouts:

| set | rollouts | stock | final draft | greedy, rule G | default sampler, rule A | flash-2's checkpoint | final over flash-2's |
|---|---|---|---|---|---|---|---|
| new test, all 24 kinds | 640 | 2.780 | **+2.30%** [2.07, 2.53] | +2.58% | +2.00% | +1.11% [0.92, 1.31] | +1.17% [0.98, 1.36] |
| new eval, checking half, the 18 new kinds | 472 | 2.825 | **+2.51%** [2.25, 2.78] | +2.63% | +2.37% | +1.01% [0.79, 1.23] | +1.48% [1.23, 1.76] |
| new transfer, questions about a table | 300 | 3.942 | **+0.95%** [0.54, 1.34] | +0.66% | +1.26% | +0.27% [−0.17, 0.72] | +0.68% [0.29, 1.02] |
| flash-1's eval, checking half | 398 | 2.691 | **+2.63%** [2.36, 2.90] | +2.94% | +2.29% | +2.01% [1.73, 2.29] | +0.60% [0.41, 0.80] |
| flash-1's transfer | 400 | 2.674 | **+1.99%** [1.65, 2.31] | +2.12% | +1.84% | +1.29% [0.97, 1.63] | +0.68% [0.40, 0.95] |

G3 (a) asks for +10% on flash-1's eval and +5% on its transfer set, and has +2.63% and +1.99%. The plan expected
this and proposed four questions in its place (its section 7):

| question | read on | it holds if | measured | |
|---|---|---|---|---|
| G3 (a), as written | flash-1's eval and transfer, rules G and A | +10% and +5% | +2.63% and +1.99% | fails |
| does breadth pay? | new eval: all 24 kinds against the old six at equal tokens | at least +0.5 points | +0.73 [0.53, 0.94] | holds |
| does depth pay? | test: every token against T of them | above 0.5 points a doubling | 0.34 [0.25, 0.44] | fails |
| does it survive shipping? | test: the 4-bit export over the stock draft's, as a share of the float32 gain | at least 80% | 100%: 2.29% of 2.30% | holds |
| speed, G3 (b) | flash-1's ring times with the final 4-bit file | 1.2× no draft, and above today's file | 1.96× against 1.91× | holds |

On tables the stock draft already yields 3.94 tokens per pass, and training adds under a point there. On the
selection rollouts the final draft has the target's top token at 73.9% of positions on flash-1's text where the
stock draft has 72.5%, and at 75.1% against 73.8% on the new. Against the stock draft's accepts it fixes 3.4
positions in 100 and breaks 2.1 on flash-1's text, and fixes 3.1 and breaks 1.9 on the new. On thinking text it
fixes 6.6 and breaks 2.6.

**Thinking text**, under rule A, which the primary score does not read: +7.92% on test [7.04, 8.84], +8.35% on the
new eval, +9.65% on the new transfer set, +7.48% on flash-1's eval and +9.26% on its transfer set. Flash-2's
checkpoint has +5.48% on test.

## 3. Breadth

Arms 7 and 8 have the same 7.93M tokens, the same loss, rate and number of steps to within 2%. Arm 7 has all of the
old six kinds' tokens and nothing else. Arm 8 has a random draw from all 24 kinds: 2.81M tokens of the old six and
5.11M of the eighteen new. Arm 8 against arm 7, each arm's averaged weights:

| set | arm 7, the old six | arm 8, all 24 kinds | arm 8 over arm 7 |
|---|---|---|---|
| new eval, checking half, the 18 new kinds | +1.23% [1.02, 1.43] | +1.97% [1.73, 2.21] | **+0.73%** [0.53, 0.94] |
| new test, all 24 kinds | +1.44% [1.23, 1.67] | +1.78% [1.57, 2.00] | +0.33% [0.17, 0.51] |
| new transfer, questions about a table | +0.83% [0.41, 1.27] | +0.75% [0.36, 1.11] | −0.08% [−0.35, 0.18] |
| flash-1's eval, checking half | +2.50% [2.21, 2.79] | +2.11% [1.85, 2.37] | −0.38% [−0.57, −0.18] |
| flash-1's transfer | +1.52% [1.18, 1.86] | +1.73% [1.40, 2.06] | +0.21% [−0.02, 0.46] |
| thinking text on test, rule A | +6.25% [5.54, 7.01] | +6.88% [6.10, 7.71] | +0.59% [0.25, 0.98] |

**Breadth pays on the new kinds and costs the old ones what their tokens were worth.** The plan's bar was +0.5
points on the new eval with a noise of 0.1, and arm 8 is 0.73 ahead. On flash-1's eval, which is the six old kinds
and nothing else, arm 7 is 0.38 ahead: it saw 2.8 times as much of that text, which is 1.5 doublings, and section
4's slope of about 0.3 points a doubling would give it 0.4. A kind of text neither arm trained on does not
separate them: flash-1's transfer set and the tables are both inside their intervals.

By kind, on the new test set and the checking half of the new eval together, 1,112 rollouts. The first column of
figures is the stock draft's tokens per pass; the last two are arm 1, which has every token, and flash-2's
checkpoint, which never saw a new kind:

| kind | rollouts | stock | arm 7, the old six | arm 8, all 24 | arm 8 over arm 7 | arm 1 | flash-2's checkpoint |
|---|---|---|---|---|---|---|---|
| `smol_rewrite` | 32 | 2.71 | +0.90% | +8.05% | **+7.09%** [4.81, 9.69] | +10.15% | +0.45% |
| `text_to_sql` | 36 | 3.46 | +2.58% | +6.15% | **+3.48%** [1.62, 5.42] | +6.30% | +1.58% |
| `billsum` | 30 | 2.69 | +1.69% | +4.77% | **+3.03%** [2.17, 3.96] | +5.86% | +1.32% |
| `smol_constraints` | 32 | 2.21 | +0.43% | +3.39% | **+2.95%** [1.42, 4.91] | +4.77% | −0.08% |
| `nemotron_tool` | 60 | 3.53 | +1.66% | +3.95% | **+2.25%** [0.86, 3.84] | +5.11% | +1.91% |
| `wildchat_en` | 76 | 2.54 | +1.47% | +2.83% | **+1.35%** [0.64, 2.26] | +3.53% | +0.89% |
| `nemotron_stem` | 70 | 3.28 | +0.20% | +1.21% | **+1.01%** [0.51, 1.57] | +1.75% | −0.03% |
| `rag12000` | 34 | 3.36 | +1.08% | +1.91% | +0.82% [−0.28, 1.73] | +1.72% | +0.40% |
| `systemchats` | 50 | 2.43 | +1.45% | +2.15% | **+0.69%** [0.13, 1.39] | +3.02% | +0.67% |
| `numinamath` | 66 | 3.73 | +0.24% | +0.90% | **+0.65%** [0.32, 1.00] | +1.01% | +0.50% |
| `agentinstruct_rc` | 36 | 2.81 | +0.85% | +1.51% | **+0.65%** [0.06, 1.25] | +2.10% | +0.80% |
| `agentinstruct_logic` | 36 | 3.16 | +1.72% | +2.29% | +0.56% [−0.01, 1.11] | +3.10% | +1.56% |
| `wildchat_east` | 74 | 2.37 | +0.94% | +1.44% | **+0.50%** [0.10, 0.90] | +2.14% | +0.65% |
| `wildchat_mid` | 68 | 2.34 | +1.36% | +1.79% | +0.42% [−0.03, 0.85] | +2.21% | +1.24% |
| `agentinstruct_code` | 54 | 3.64 | +1.06% | +1.45% | **+0.39%** [0.10, 0.72] | +2.10% | +1.01% |
| `agentinstruct_edit` | 32 | 3.24 | +1.07% | +1.37% | +0.29% [−0.15, 0.76] | +1.27% | +1.38% |
| `wildchat_west` | 82 | 2.48 | +1.82% | +1.82% | −0.01% [−0.32, 0.30] | +2.31% | +1.41% |
| `agentinstruct_creative` | 52 | 2.57 | +1.29% | +1.16% | −0.12% [−0.49, 0.23] | +1.66% | +1.04% |
| `aya` (old) | 20 | 2.39 | +1.80% | +1.63% | −0.17% [−0.79, 0.53] | +2.14% | +1.40% |
| `oasst2` (old) | 32 | 2.46 | +2.09% | +1.79% | −0.29% [−1.09, 0.39] | +1.63% | +1.88% |
| `ultrachat` (old) | 44 | 2.43 | +2.31% | +1.96% | −0.34% [−0.87, 0.17] | +2.55% | +1.45% |
| `magicoder` (old) | 44 | 3.63 | +2.82% | +2.38% | −0.43% [−0.98, 0.25] | +2.27% | +2.13% |
| `dolly` (old) | 20 | 2.61 | +2.55% | +2.10% | −0.44% [−1.40, 0.39] | +2.42% | +2.36% |
| `gsm8k` (old) | 32 | 4.00 | +3.85% | +2.91% | **−0.91%** [−1.78, −0.14] | +3.71% | +3.01% |

A lead whose interval excludes zero is in bold; a kind has 20 to 82 rollouts, so its own interval is wide.

- **The kinds that gain most have a shape the old six do not have.** Rewriting under a system prompt, SQL from a
  schema, a summary of a bill, an answer held to a format, a tool call: each gains 2 to 7 points from being
  trained on, with 0.17M to 0.47M tokens of its kind in the whole recording and about a third of that in arm 8.
  That is the plan's point that a kind pays from its first tokens, on five kinds where it had one.
- **Chat in other languages, code and writing are already covered.** Real traffic in Romance languages, creative
  writing and code tasks gain within half a point of what the old six give them. The old six have synthetic chat,
  code and 67 languages.
- **Real English traffic is not covered by synthetic chat**: +1.35% from being trained on.
- **Every old kind is behind in arm 8, by 0.2 to 0.9**, each inside its interval but GSM8K. On flash-1's eval,
  which is these six kinds, that is the −0.38%.
- **Arm 1 has both.** With every token it is ahead of arm 8 on 20 of the 24 kinds, and level with arm 7 on the
  old six: ahead on two and behind on four, by 0.6 points at most.

## 4. Depth

Two readings, and flash-2's beside them.

**Two runs that share no schedule.** Arm 1 has every token and arm 8 a random 7.93M of them, all 24 kinds in both:
1.49 doublings. Arm 1 over arm 8:

| set | arm 1 over arm 8 | points a doubling |
|---|---|---|
| new test | +0.51% [0.37, 0.65] | **0.34** [0.25, 0.44] |
| new eval, checking half | +0.53% [0.37, 0.69] | 0.36 |
| new transfer | +0.20% [−0.04, 0.43] | 0.13 |
| flash-1's eval, checking half | +0.51% [0.34, 0.67] | 0.34 |
| flash-1's transfer | +0.25% [0.01, 0.48] | 0.17 |
| thinking text on test, rule A | +0.97% [0.71, 1.24] | 0.65 |

**Across arm 1's pass.** Every batch of a single pass is new text, so the averaged weights at each tenth of the
pass are a draft that has seen that much. Against the stock draft:

| tokens seen | new test | new eval, checking half | flash-1's eval, checking half | flash-1's transfer | thinking text on test, rule A |
|---|---|---|---|---|---|
| 2.2M | +1.50% | +1.56% | +1.79% | +1.29% | +6.06% |
| 4.4M | +1.67% | +1.81% | +1.90% | +1.54% | +6.63% |
| 6.7M | +1.84% | +2.01% | +2.12% | +1.59% | +7.00% |
| 8.9M | +1.96% | +2.17% | +2.19% | +1.45% | +7.33% |
| 11.1M | +2.02% | +2.31% | +2.33% | +1.63% | +7.49% |
| 13.3M | +2.08% | +2.35% | +2.40% | +1.94% | +7.66% |
| 15.5M | +2.18% | +2.40% | +2.46% | +1.80% | +7.75% |
| 17.8M | +2.25% | +2.44% | +2.55% | +1.81% | +7.83% |
| 20.0M | +2.30% | +2.48% | +2.60% | +1.90% | +7.83% |
| 22.2M | +2.30% | +2.51% | +2.63% | +1.99% | +7.92% |

From 2.2M to 22.2M tokens is 3.3 doublings and +0.80 points on test: 0.24 a doubling. The last doubling, from
11.1M, added 0.28 on test, 0.20 on the new eval, 0.30 on flash-1's eval and 0.43 on thinking text. The rate falls
along the pass, so a point of this curve is not a run of that size; the two runs above are, and they agree with
it. An interval at one size is about ±0.25, and the points share their rollouts, so the differences between them
are much tighter than that.

**With flash-2's sizes, on flash-1's eval.** Flash-2 gave each of four sizes the same 952 steps, with the standard
loss; arm 7 has the same six kinds and one pass:

| train tokens, the six old kinds | flash-1's eval, checking half | flash-1's transfer |
|---|---|---|
| 0.28M | +1.35% [1.09, 1.60] | +0.26% [−0.06, 0.57] |
| 0.55M | +1.29% [1.04, 1.55] | +0.60% [0.28, 0.92] |
| 1.07M | +1.62% [1.35, 1.87] | +0.76% [0.46, 1.08] |
| 2.14M | +1.98% [1.71, 2.24] | +0.95% [0.61, 1.28] |
| 7.93M, arm 7 | +2.50% [2.21, 2.79] | +1.52% [1.18, 1.86] |

From 2.14M to 7.93M is 1.9 doublings and +0.52 points: 0.28 a doubling, where flash-2's last two doublings gave
0.33 and 0.36.

**So the slope held at ten times the data, and it is under the bar.** Every reading on ordinary text is between
0.13 and 0.36 points a doubling, where the plan asked for more than 0.5 before anything more is recorded. The
recording cost $37.83 of teacher time for 20.07M tokens. A doubling of it is about $40 and two trainers, for about
a third of a point. The curve has not flattened, so it is not a ceiling; it is a price. Thinking text is the
exception in size and not in kind: 0.65 points a doubling between the two runs, from a base of +7%.

## 5. What each arm settled

### 5.1 The loss: level again

Arm 2 has the standard loss, half KL and half total variation against the target's recorded distribution, where
arm 1 has `lk-served`, the loss on the distribution the mesh draws from. Arm 2 over arm 1:

| set | rules G and A | default sampler, rule C, each draft at its best temperature |
|---|---|---|
| new test | −0.07% [−0.17, 0.03] | −0.02% [−0.09, 0.05] |
| new eval, checking half | −0.16% [−0.28, −0.04] | |
| new transfer | +0.08% [−0.12, 0.30] | |
| flash-1's eval, checking half | −0.06% [−0.17, 0.06] | |
| flash-1's transfer | −0.30% [−0.47, −0.11] | |
| thinking text on test | −0.08% [−0.27, 0.10] under rule A | −0.09% [−0.20, 0.02] |

`lk-served` is ahead by a tenth to three tenths of a point on two sets and level on the rest. That is flash-2's
finding at ten times the size: the two losses reach the same draft, and `lk-served` stays the base because it is
never behind. During training, with the draft drawn at the target's temperature, rule C read `lk-served` at +3.87%
on flash-1's selection rollouts and the standard loss at +3.08%. At each draft's best temperature that difference
is gone, as the plan's section 1.4 found: it is a temperature and not a better draft.

### 5.2 The rate: flat from 1e-6 to 4e-6

Arms 3 and 4 are arm 1 at half its rate and at twice. Against arm 1:

| set | 1e-6 over 2e-6 | 4e-6 over 2e-6 |
|---|---|---|
| new test | −0.10% [−0.20, 0.00] | −0.04% [−0.15, 0.07] |
| new eval, checking half | −0.11% [−0.22, 0.00] | −0.16% [−0.29, −0.02] |
| new transfer | −0.01% [−0.21, 0.20] | +0.11% [−0.12, 0.35] |
| flash-1's eval, checking half | −0.09% [−0.22, 0.03] | −0.11% [−0.26, 0.03] |
| flash-1's transfer | −0.10% [−0.25, 0.07] | −0.12% [−0.30, 0.06] |
| thinking text on test, rule A | −0.45% [−0.64, −0.26] | 0.00% [−0.19, 0.18] |

2e-6 is the best of the three on four of the five sets, by about a tenth of a point, which is the noise between
two runs. Thinking text is the one place the rate shows: half a point less at 1e-6. The plan asked whether the best
rate falls when a run has five times the steps. It does not: flash-2 had 4e-6 0.28% behind over 952 steps, and
over 5,033 it is level. Along the pass the three differ more than at its end. A fifth of the way in, flash-1's
selection rollouts read +1.80% at 1e-6, +1.70% at 2e-6 and +1.11% at 4e-6; the falling rate brings them together.

### 5.3 Total variation with cross-entropy on the top token

Arm 5 has the loss of NVIDIA's code for this draft: nine parts total variation to one of cross-entropy on the
target's top token. It ran on half the tokens, 11.0M, so it is read against what the base loss has at that size,
which lies between arm 8 at 7.93M and arm 1 at 22.21M. The last column places 11.0M between them on a log scale:

| set | arm 8, 7.93M | arm 5, 11.0M | arm 1, 22.21M | the base loss at 11.0M |
|---|---|---|---|---|
| new test | +1.78% | +1.94% [1.72, 2.15] | +2.30% | +1.94% |
| new eval, checking half | +1.97% | +2.20% [1.95, 2.44] | +2.51% | +2.14% |
| new transfer | +0.75% | +0.88% [0.47, 1.29] | +0.95% | +0.81% |
| flash-1's eval, checking half | +2.11% | +2.21% [1.93, 2.49] | +2.63% | +2.27% |
| flash-1's transfer | +1.73% | +1.69% [1.37, 2.02] | +1.99% | +1.81% |
| thinking text on test, rule A | +6.88% | +7.12% [6.31, 7.99] | +7.92% | +7.21% |
| default sampler on test, rule C, each draft at its best temperature | +1.80% | +1.86% [1.63, 2.10] | +2.25% | +1.95% |

It lands where the base loss would, within 0.12 points on every set. A term aimed at the top token buys nothing
that the other losses do not: it is the third loss of this pilot to reach the same draft.

### 5.4 Thinking text

Arm 6 is arm 8 without thinking text: the same 7.93M tokens, all of them ordinary text, where arm 8 has 39% of
its tokens in thinking text. Arm 6 over arm 8:

| set | rules G and A | thinking text, rule A |
|---|---|---|
| new test | +0.23% [0.08, 0.38] | **−5.17%** [−5.85, −4.51] |
| new eval, checking half | +0.35% [0.20, 0.51] | |
| new transfer | +0.30% [0.01, 0.58] | |
| flash-1's eval, checking half | +0.29% [0.10, 0.47] | |
| flash-1's transfer | +0.09% [−0.13, 0.29] | |

- **Thinking text is learned from thinking text.** Without it the draft gains 1.35% on thinking text [1.07, 1.65];
  with it, 6.88%. Ordinary text carries over a fifth of the gain.
- **It costs ordinary text a quarter of a point.** Arm 6 has 1.6 times as much ordinary text as arm 8, three
  quarters of a doubling, and is 0.2 to 0.35 points ahead on it: the slope of section 4 again.
- **So the share of thinking text is a trade with a known price**, and it is the plan's open question of how much
  of the mesh's traffic thinks. At 39% of the tokens, as recorded, thinking text gains 7 to 8% and ordinary text
  gives up about a quarter of a point of its 2.3%.

### 5.5 The averaged weights

The running average of the weights against the last step's own, arm 1: −0.01% on test (−0.03 to 0.02), and within
0.04% on every set. With a rate that ends at zero the last tenth of the steps hardly moves, so there is nothing to
average. It costs 2.2 GiB and can go.

## 6. What ships

The final weights were exported at home with the kit's command (`draftkit export --calib`), which makes the 4-bit
file as today's file was made: an importance matrix of 400,000 tokens of text the target wrote, and the same mix
of precisions (the plan's section 6). Each file was replayed through llama.cpp at the pinned tag over the new test
set and flash-1's eval and transfer sets. Tokens per pass at 4 drafted tokens under rules G and A, against the
file the mesh loads today, bartowski's Q4_K_M of the stock draft:

| file | MB | new test | flash-1's eval | flash-1's transfer | over the stock draft's file of the same kind, test | thinking text on test |
|---|---|---|---|---|---|---|
| the weights in float32, in PyTorch | | +3.54% [3.31, 3.79] | +3.94% [3.60, 4.26] | +3.12% [2.75, 3.49] | +2.29% [2.06, 2.52] | +8.97% |
| bf16 | 1,517 | +3.55% [3.32, 3.80] | +3.91% [3.56, 4.24] | +3.09% [2.72, 3.46] | +2.29% [2.06, 2.52] | +8.95% |
| Q8_0 | 812 | +3.57% [3.33, 3.81] | +3.93% [3.57, 4.27] | +3.11% [2.74, 3.48] | +2.33% [2.10, 2.55] | +8.94% |
| **Q4_K_M, the kit's export** | 568 | **+2.54%** [2.31, 2.78] | **+2.72%** [2.38, 3.05] | **+2.45%** [2.10, 2.79] | +2.29% [2.05, 2.54] | +7.72% |
| today's file | 580 | 0 | 0 | 0 | | 0 |

For comparison, on test: the stock draft exported the same way is 0.24% above today's file, flash-2's checkpoint
1.36%; as Q8_0 files they are 1.22% and 2.34% above.

- **The gain survives the file.** File against file of the same kind, the final draft is 2.29% above the stock
  draft at 4 bits and 2.33% at 8, where the float32 weights have 2.29%. On flash-1's eval and transfer the 4-bit
  pair has 2.48% and 2.31% where float32 has 2.62% and 1.99%.
- **Four bits cost a point, whatever the weights.** The final draft's 4-bit file yields 0.97% fewer tokens per pass
  than its float32 weights on test, 1.17% fewer on flash-1's eval and 0.65% fewer on its transfer set. The stock
  draft's loses 0.97% on test. Q8_0 and bf16 are within 0.03% of float32.
- **So eight bits are worth a point.** As a Q8_0 file the final draft is 1.0% above its own 4-bit export on test
  and 1.2% above on flash-1's eval, in a file 40% larger than today's. It is the faster draft only if its step on
  the head's card is under 4.7 ms where today's is 4.38: 1% more tokens per pass pays for a step up to 7% slower.
  Nobody has timed it.
- **G4's quantisation check, as before.** The 4-bit export picks the bf16 file's top token at 93.3% of positions
  and the Q8_0 file at 99.2%; the check asks for 99%. The plan's section 6 says why no 4-bit file can pass it and
  why the replay against today's file is the check that counts.

## 7. Rule C and the draft's temperature

Rule C lets the draft be drawn at a temperature of its own. Each draft's best temperature was chosen on selection
rollouts and is read here on the others. On the default sampler, against today's mesh, which is the stock draft
under rule A:

| set | training alone, rule A | rule C alone, the stock draft at its best temperature | training under rule C, each draft at its best | both together |
|---|---|---|---|---|
| new test | +2.00% [1.70, 2.32] | +3.41% | +2.25% [2.01, 2.52] | **+5.74%** |
| new eval, checking half | +2.37% [1.99, 2.77] | +3.54% | +2.52% [2.23, 2.86] | +6.16% |
| new transfer | +1.26% [0.65, 1.84] | +2.42% | +1.09% [0.65, 1.53] | +3.54% |
| flash-1's eval, checking half | +2.29% [1.94, 2.64] | +2.75% | +2.44% [2.14, 2.73] | +5.25% |
| flash-1's transfer | +1.84% [1.37, 2.28] | +3.11% | +2.15% [1.84, 2.43] | +5.33% |

And on thinking text:

| set | training alone, rule A | rule C alone | training under rule C | both together |
|---|---|---|---|---|
| new test | +7.92% [7.04, 8.84] | +3.41% | +10.13% [8.85, 11.46] | **+13.89%** |
| new eval, checking half | +8.35% [7.40, 9.46] | +3.59% | +10.79% [9.32, 12.49] | +14.76% |
| new transfer | +9.65% [8.22, 11.37] | +2.31% | +12.87% [10.87, 14.86] | +15.48% |
| flash-1's eval, checking half | +7.48% [6.87, 8.09] | +3.13% | +9.25% [8.39, 10.13] | +12.66% |
| flash-1's transfer | +9.26% [8.04, 10.72] | +2.82% | +10.01% [8.57, 11.72] | +13.11% |

- **The best temperatures are where the plan found them.** The stock draft is best at 0.5 on the new sets and 0.4
  on flash-1's; the final draft at 0.6 on the new sets and 0.5 on flash-1's, and at 0.7 on thinking text.
- **The rule and the training add.** On the default sampler training is worth about as much under rule C as under
  rule A, 1.1 to 2.5% against 1.3 to 2.4%, and the rule's own 2.4 to 3.5% comes on top. On thinking text training
  is worth more under rule C than under rule A.
- **It is still an engine change.** Rule C needs a new Pick in the mesh, which draws other tokens than today for
  the same seed. Nothing here was run on a mesh.

## 8. A larger draft, untrained

The stock Qwen3.5-2B, with no training, over the same rollouts as the stock 0.8B:

| set | the stock 2B over the stock 0.8B | the final 0.8B over the stock 0.8B |
|---|---|---|
| new test | **+8.51%** [8.11, 8.92] | +2.30% |
| new eval, checking half | +7.97% [7.50, 8.42] | +2.51% |
| new transfer | +3.04% [2.35, 3.73] | +0.95% |
| flash-1's eval, checking half | +8.84% [8.28, 9.33] | +2.63% |
| flash-1's transfer | +7.68% [7.13, 8.21] | +1.99% |
| thinking text on test, rule A | +5.75% [5.07, 6.44] | +7.92% |
| default sampler on test, rule C, each at its best temperature | +9.14% [8.61, 9.67] | +2.25% |

- **Size is worth three to four times what training has been**, on every kind of ordinary text. The plan said that
  if this were so, "that is the next question, not more data".
- **On thinking text the trained 0.8B is ahead of the untrained 2B.** Training taught the small draft something
  about thinking text that size alone does not bring.
- **It is a bound on tokens per pass and not on speed.** On flash-1's ring a round of 4 drafted tokens is a pass
  of 112.6 ms and four draft steps of 4.38 ms. A draft that yields 8.5% more tokens per pass is the faster one
  only if its step is under 7.1 ms; against the final 0.8B, under 6.4 ms. The 2B has two and a half times the
  weights. Its step on the head's card was not measured, and neither was what training would add to it.

## 9. Speed on the ring

No ring was rented. These are flash-1's ring times, a pass of 112.6 ms and a draft step of 4.38 ms, with the
tokens per pass each file has in replay, at the draft length that is best for it (4 for every file):

| draft file | new test, against no draft | tokens a second | flash-1's eval, against no draft | tokens a second |
|---|---|---|---|---|
| today's file | 1.908× | 20.16 | 1.864× | 19.70 |
| the stock draft, the kit's 4-bit export | 1.912× | 20.20 | 1.867× | 19.73 |
| flash-2's checkpoint, the kit's 4-bit export | 1.933× | 20.42 | 1.902× | 20.11 |
| **the final draft, the kit's 4-bit export** | **1.956×** | **20.67** | **1.913×** | **20.21** |
| the final draft, Q8_0, if its step costs what a 4-bit step does | 1.976× | 20.88 | 1.933× | 20.42 |

G3 (b) asks for 1.2× the no-draft speed and passes with any of them. What the final draft adds to today's mesh is
2.5% of speed on ordinary text.

## 10. Cost, time and memory

| machine | rented, CET | hours | $ an hour | cost |
|---|---|---|---|---|
| teacher: two RTX PRO 6000 Blackwell (97 GB each), Illinois | 3 December 21:10 to 4 December 15:44 | 18.56 | 2.2815 | $42.35 |
| second trainer: RTX 5090, Texas | 16:00 to 21:24 | 5.40 | 0.7507 | $4.05 |
| first trainer: RTX 5090, Florida | 17:12 to 23:12 | 6.00 | 0.6578 | $3.95 |
| a machine in Japan that never started | 16:47 to 17:11 | 0.39 | 0.54 | $0.21 at most |
| the trainers by the account's credit: $36.17 before, $28.03 after | | | | **$8.14** |
| all: the teacher's hours and the trainers' credit | | | | **$50.49** |

- **Against what you approved.** The teacher: $45 with a stop at $55, and $42.35 spent. The trainers: about $11
  with a stop at $16, and $8.14 spent, disk and traffic included. The plan had about $58 in all.
- **Nothing is left running.** Each machine was released by a background job that pulled its files, checked every
  one against the machine's own checksums (167, 273 and 369 files) and destroyed it. The account lists no machine.
- **Idle time.** The second trainer's 40 minutes, about $0.50. A release looks for the pilot's last line every
  five minutes, so each machine also stood for up to five minutes after its last replay.
- **Trainers.** The plan expected 9.5 and 8 hours on cards at $0.42 an hour. RTX 5090s were what was on offer:
  1.6 to 1.8 times the price for two thirds of the hours.
- **Speed.** Training ran at 5,800 to 7,600 loss positions a second, 0.6 to 0.8 seconds a step, where flash-2 had
  2,700 on an RTX 5000 Ada. An arm over all 22.2M tokens took 71 to 79 minutes with its eleven evaluations of 70
  to 80 seconds; an arm of 7.9M took 35 to 38. A replay took 1.9 minutes over flash-1's sets and 2.7 over the new.
- **Memory.** 15.8 GiB at the peak, measured before the arms, on a card of 32 GB. Flash-2 held 21.7 GiB.
- **At home.** The export and the six replays of its files took an hour and 38 minutes on this Mac; the analysis
  takes six minutes.
- **What is kept.** Every arm's last step and its averaged weights in float32, 3 GB each: 29 and 28 GB from the two
  trainers. The recording is 5.1 GB.

## 11. Not done, and yours to decide

Not done in this pilot:

- **A consumer in the mesh loading the exported file.** The replay runs the file through llama.cpp at the pinned
  tag and writes its top 20 tokens per position; it does not start `bin/consumer` or a ring. The export also
  writes the folder a consumer takes (`runs/flash-3/local/export/final/mesh-model`: the 4-bit file with the
  tokenizer, the chat template and the config). That load, and a few minutes of a ring, are what stands between
  this file and the mesh.
- **Level 2 and the target's own MTP head.** Not in what you approved, and not run.
- **The step time of a Q8_0 draft and of a 2B draft on the head's card.** Sections 6 and 8 give the step each
  has to beat.
- **A second order of the data.** The noise between two runs is flash-2's: about 0.1 points.
- **The convolution's kernel from the Hub**, which the plan put at a tenth of the training speed.
- **Flash-2's recipe once more with the float mode set**, for the reason in section 1.2.
- **Training the 2B.**

Yours to decide, from the plan's section 10 and from what this run found:

1. **Whether the final draft replaces today's file.** I would, after the consumer has loaded it.
2. **Four bits or eight.** A point of tokens per pass against a file 40% larger and a step that has to stay under
   4.7 ms.
3. **The acceptance rule.** Rule C at a draft temperature near 0.6 is worth 3.4% with no training and 5.7% with
   the final draft, on the default sampler.
4. **The 2B as the draft.** A timing on the head's card settles whether it is worth a pilot of its own.
5. **How much of the mesh's traffic thinks.** It weights every figure above: ordinary text gains 2.3% and
   thinking text 7.9%.
6. **The gate.** At 0.3 points a doubling, +10% is not within reach of any amount of text this project would
   record.
7. Open since the plan: the MTP head on our prompts, where the draft lives in public, and the four gated prompt
   sets.

## 12. How each number was made

Everything comes from the run's files, by [`analysis.py`](analysis.py)
(`uv run python reports/flash-3/analysis.py`, six minutes), which writes [`data.json`](data.json) and the page's
data files in [`page/data`](page/data). [`recording.py`](recording.py) counts the shards into
[`recording.json`](recording.json).

- **Tokens per pass.** A replay runs a draft over recorded text and writes, per rollout and rule, whether each
  position would be accepted (`draftkit replay`). Tokens per pass at 4 drafted tokens, τ(4), is the tokens a round
  of 4 drafted tokens and one pass of the target yields on average. The primary score is the mean of greedy text
  under rule G and the mesh's default sampler under rule A. A gain is a draft against the stock draft on the same
  rollouts.
- **Intervals** are 95%, from 2,000 resamples of the rollouts, both drafts on the same resample.
- **Which rollouts.** A checkpoint is read during training on flash-1's 800 selection rollouts and on the selecting
  half of the new eval. Every figure of this report but section 1.3's is on rollouts that chose nothing: the new
  test set, the checking half of the new eval, the new transfer set, the checking half of flash-1's eval and its
  transfer set. By kind, the new test set and the checking half of the new eval are read together.
- **The arms** are each arm's averaged weights at its last step, replayed on the trainer that trained it, against
  the stock draft replayed on a trainer. The stock draft replayed on the trainer and on this Mac is 0.01% apart on
  test.
- **Rule C.** A replay holds rule C with the draft drawn at 0.3 to 0.8 and at 1 times the rollout's temperature. A
  draft's best is chosen on the selecting rollouts and read on the others. Flash-1's selection rollouts have no
  thinking text, so on flash-1's sets thinking text is read at the temperatures chosen on the new eval's selecting
  half.
- **The final draft** is the arm of 1 to 5 with the highest mean of its two gains on the selection rollouts, read
  from each arm's `result.json`.
- **The files** are `draftkit export --calib` of the final weights, replayed here through llama.cpp at the pinned
  tag (`infra/gguf_topk.cpp` writes a file's top 20 tokens per position, and `draftkit replay --draft <file>.gguf`
  reads them), against today's file replayed the same way.
- **Speed** is `draftkit.project` with flash-1's ring times and each file's replay.
- **Cost** is each rental's hours by its price, from `runs/flash-3/manifest/offers.jsonl`, and the account's
  credit before and after.

| | |
|---|---|
| `runs/flash-3/teacher/rollouts` | the recording: train, eval, test and transfer shards |
| `runs/flash-3/trainer`, `trainer2` | each trainer's log, its arms (`train/<arm>`: metrics, result and the final weights) and replays (`replay/<arm>-ema-new`, `-old`) |
| `runs/flash-3/local/export/final` | the exported files |
| `runs/flash-3/local/replay` | the replays made on this Mac: the baselines and the files |
| `runs/flash-3/manifest` | the prompts, the offers and rentals, the versions |

`runs/flash-3` is on the SSD, as the earlier runs are.
