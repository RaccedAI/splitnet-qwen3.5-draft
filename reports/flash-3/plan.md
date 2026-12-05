# Run flash-3: the third pilot, plan

**The pilot has run.** Its outcome is in [`report.md`](report.md) and on the page
[Flash-3 Pilot Outcome](https://claude.ai/artifact/VEiMuNez6jmVwEnXKzLhD6). What follows is the plan as it stood on
the morning of 4 December; where the run went otherwise (two RTX 5090 trainers for 5.4 and 6.0 hours where it
expects 9.5 and 8 on slower cards), the report's section 1 says so.

Written 2026-12-03, and brought up to date on the morning of 4 December with what was measured while the teacher
records: the baselines on the new held-out sets (5.5), the files the mesh would load (6) and the trainers' time
(5.4). The teacher was rented on the evening of the 3rd, on your go (section 4); the trainers are approved and not
yet rented. It builds on [`reports/flash-2/report.md`](../flash-2/report.md) and
[`reports/flash-1/training-review.md`](../flash-1/training-review.md), and adds three readings of run flash-2's files
that neither has (section 1; [`evidence.py`](evidence.py) makes them). The prompt sources, their licences and their
counts are in [`data-sources.md`](data-sources.md). The same plan as a page:
[Flash-3 Pilot Plan](https://claude.ai/artifact/Ku2dkG8RkSkcQE5pWRgpP2).

## The short version

**Flash-3 spends the third pilot on the one lever the first two did not test: how many kinds of text the draft is
trained on.**

1. **The recipe is settled and the gate is not met.** Flash-2's chosen checkpoint yields 1.85% more tokens per pass
   than the stock draft on eval and 0.95% more on transfer; G3 (a) wants 10% and 5%. The rate, the order of the data,
   the embedding table and token selection each moved nothing that shows. One change seemed to: `lk-served`, the
   loss taken on the distribution the mesh draws from, read best under rule C. Point 2 says what that was.
2. **The draft learns two things at two speeds, and the fast one is mostly a temperature.** In its first 0.43M
   tokens `lk-served` moves the score read under rule C by 2.5%. A sweep run for this plan shows what that is: under
   rule C the stock draft gains 5.8% by drawing at a temperature of 0.5 where replay gave it the target's 1.0, with
   no training. With each draft at its best temperature the two losses are level (2.752 and 2.754 tokens per pass),
   and training is worth 1.9% on the default sampler under rule C, about what it is worth under rule A (1.7%). So
   the loss is not a lever either. What is left is slow under every loss and both rules, about 0.3 points
   for each doubling of the text seen, and runs at 1e-6 and 2e-6 follow the same curve.
3. **A source pays from its first tokens.** Read source by source, an eighth of the data was already most of the
   gain: GSM8K gained 1.6% from 24,000 tokens of GSM8K and 2.4% from 180,000. The source the draft never trained on
   had 0.3% at that point and 0.95% at the end, half of what a trained-on source has. So the first 50,000 tokens of a
   kind of text are worth about a point on that kind, and the next 500,000 another half.
4. **So the pilot buys breadth first, then depth.** The manifest is built: 100,000 train prompts of 24 kinds from 14
   public sets where flash-1 had six kinds from six, with real traffic in thirteen languages, tool calls, system
   prompts and long documents among the new ones (section 3). The teacher records until 20M train tokens or $45,
   whichever comes first: four to nine times flash-1's 2.14M, depending on a speed its first hour measures.
5. **The recipe changes little.** One pass over text that is all new, the rate 2e-6 with 1e-6 and 4e-6 beside it,
   and a running average of the weights scored beside the last step. `lk-served` stays the base loss because its
   score is flatter around its best temperature, with the standard loss beside it; one more loss is tried once, nine
   parts total variation to one of cross-entropy on the target's top token, from NVIDIA's code for this same draft.
6. **It is scored as it would ship.** On five held-out sets, two of them from flash-1 for continuity, and through the
   files llama.cpp loads, which no pilot had done. Measured on 4 December with flash-2's checkpoint (section 6): the
   4-bit file the mesh loads today yields 1.2% fewer tokens per pass than the same weights in float32, as much as
   flash-2's training gained, and the gain survives the file. How the file is quantised is worth more than a
   point: a plain 4-bit export, the kit's until now, would have left flash-2's checkpoint 0.24% above today's file;
   the export now follows today's file and leaves it 1.36% above. As an 8-bit file it is 2.34% above.
7. **Two findings outside the training.** Rule C with the draft drawn at a temperature near 0.5 is worth 2.6% on
   the default sampler and 3.1% on thinking text over today's mesh, with the stock draft: an engine change and no
   training (section 1.4). It adds to what training gives: 4.6% and 10.8% together. And Flash-Next's own MTP head
   and a trained head drafter are now reported, by their vendor, at 2.5 to 3.3 tokens per pass with 3 drafted tokens
   on thinking text, where the tuned 0.8B has 2.4 to 2.5 (section 6).
8. **What to expect.** Carrying flash-2's slopes to 10M to 20M tokens: +2.1 to +2.9% on the old eval under rules G
   and A, about the same under rule C once each draft has its best temperature, +1.7 to +2.6% on the new kinds of
   text where an unseen kind has about +1.1% today, and thinking text between its present +7.4% and +9%. **Flash-3
   will not pass G3 (a) as written.** What it settles is whether breadth pays, whether the slope holds at ten times the data, and whether
   the gain survives the file that ships (section 7).
9. **Cost.** About $58 of rented time and two days: $45 for the teacher, $11 for two trainers with a stop at $16, $2
   of disk and traffic. Flash-1 cost $20.37 and flash-2 $7.32.

**Where it stands** (4 December, 08:30). You approved the teacher on 2026-12-03 ($45, stop $55) and it was rented
at 21:10. It records at 335 tokens a second: half of the 20M train tokens are home, the cap is due about 15:45 and
the release runs by the clock (section 4). You approved the trainers that night (about $11, stop $16) and topped up
the credit; they are rented when the recordings are verified at home, and about $8 is now expected (5.4). **What
still needs your word**: how much of the mesh's traffic thinks, and whether the four questions of section 7 may
stand in for the +10% gate (section 10).

## 1. What the two pilots leave

Both pilots trained on the same recordings: 2.14M tokens that Qwen3.8-Flash-Next wrote to 4,000 prompts from six
public sets. Figures in 1.1 are flash-2's report's. The rest are computed for this plan from `runs/flash-2`.

### 1.1 The recipe is settled

| question | answer | where |
|---|---|---|
| the learning rate | 2e-6 at 4,500 loss positions a step; 1e-6 is level (+0.03% [−0.05, 0.11]), 4e-6 is 0.28% worse, 1.6e-5 ends below stock | flash-2, section 3 |
| the embedding table | frozen costs nothing: −0.01% [−0.04, 0.02] with it trained | 4.1 |
| the order of the data | 0.01 to 0.04 points between two orders: the noise other arms are read against | 4.2 |
| token selection (AdaSPEC) | +0.01% [−0.04, 0.06] | 4.4 |
| a second pass | the training loss falls 13.6% on repeated text and not at all on unseen text | 6 |
| the loss | `lk-served` is level under rules G and A (−0.01% [−0.10, 0.07]), +0.90% under C, +2.22% on thinking text under C; KL alone on the served distribution is worse than the standard loss. Section 1.4 here: with each draft at its best temperature the lead under C is gone | 4.3 |
| the gate | +1.85% [1.70, 2.00] on eval, +0.95% [0.62, 1.28] on transfer; 3.0% of the distance from the stock draft to a perfect one | 2 |

### 1.2 Shape at once, content slowly

Each checkpoint of the first pass on the 800 selection rollouts, against the stock draft. Every batch of a first pass
is text the draft has not seen, so a row is also a point of a learning curve.

| step | train tokens seen | `lk-served`, read under C | standard loss, read under C | `lk-served`, rules G and A | standard loss, rules G and A | `lk-served`: held-out KL, TV |
|---|---|---|---|---|---|---|
| 95 | 0.43M | +2.53% | +1.73% | +1.10% | +1.12% | +1.9%, −8.8% |
| 190 | 0.85M | +2.81% | +2.07% | +1.34% | +1.34% | +0.6%, −9.1% |
| 285 | 1.28M | +2.98% | +2.21% | +1.55% | +1.51% | −0.3%, −9.1% |
| 380 | 1.70M | +3.18% | +2.48% | +1.65% | +1.66% | −0.4%, −9.4% |
| 475 | 2.13M | +3.17% | +2.51% | +1.87% | +1.79% | −1.6%, −9.0% |

- **The shape comes first and is nearly free.** By step 95 `lk-served` has lowered total variation by 8.8% and holds
  2.5 of the 3.2 points it will have under rule C. It carries over whole: on the default sampler under rule C the
  checkpoint gains 5.2% on eval and 5.4% on the transfer source it never saw.
- **Most of the shape is a temperature.** Replay gives the draft the target's temperature under rule C. Recent work
  finds drafts underconfident there ([2611.33111](https://arxiv.org/abs/2611.33111),
  [vLLM PR 67770](https://github.com/vllm-project/vllm/pull/67770)), and section 1.4 measures it on our recordings:
  the stock draft's best temperature is 0.5, where it scores 5.8% above its own rule C figure at 1.0. The rule C
  columns of this table are all at 1.0, so the first 2.5 points of `lk-served` are mostly the draft learning to draw
  cooler, which a setting does as well.
- **The content comes at 0.3 points a doubling, whatever the loss and the reading.** From 0.43M to 1.70M tokens, two
  doublings, `lk-served` adds 0.65 points under C and 0.55 under G and A; the standard loss adds 0.75 and 0.54.
- **The rate is not what holds it back.** The 1e-6 run starts slower (+0.79% at step 95) and is on the 2e-6 run's
  curve from step 285: +1.59% against +1.51%, held-out KL −3.8% for both.

### 1.3 A source pays from its first tokens

Flash-2 trained the chosen recipe on the first eighth, quarter and half of the train rollouts and on all of them.
Gain over stock on each source's own eval text (mean of greedy text under rule G and the default sampler under rule
A), with the tokens of that source among the train rollouts of each size:

| source | an eighth | a quarter | half | all |
|---|---|---|---|---|
| GSM8K, maths | 24k: +1.62% | 44k: +1.85% | 90k: +2.41% | 180k: +2.39% |
| Magicoder, code | 68k: +1.92% | 129k: +2.05% | 260k: +2.44% | 522k: +2.53% |
| Dolly, instructions | 35k: +1.56% | 62k: +1.49% | 105k: +1.83% | 203k: +2.13% |
| UltraChat, chat | 73k: +1.14% | 156k: +1.19% | 280k: +1.38% | 559k: +1.84% |
| oasst2, chat | 46k: +1.20% | 95k: +0.99% | 201k: +1.15% | 405k: +1.47% |
| Aya, dozens of languages | 34k: +0.23% | 69k: +0.15% | 132k: +0.74% | 270k: +1.26% |
| CNN/DailyMail, never trained on | none: +0.26% | none: +0.59% | none: +0.76% | none: +0.95% |
| thinking text, all sources, rule A | 65k: +4.03% | 131k: +4.90% | 247k: +5.72% | 528k: +5.76% |

- **An eighth of the data was most of it.** Five of the six sources have 62 to 82% of their final gain after the
  first eighth, from 24,000 to 73,000 tokens of their own.
- **Seen against unseen is about a point.** With the first eighth the trained-on sources other than Aya gain 1.1 to
  1.9% and the unseen one 0.3%; with all of it, 1.5 to 2.5% and 0.95%.
- **Aya is the exception that shows the rule.** Its tokens are spread over dozens of languages, a few thousand each.
  It gains nothing from the first quarter and is the one source still rising steeply at the end.
- **Thinking text is the same pattern at a larger size**: 4.0 of its 5.8 points come with the first 65,000 thinking
  tokens. The stock 0.8B does not think by default; the target does.

These sizes grow every source at once, so a source's own tokens and the total are not separated here. Arms 7 and 8
of section 5 separate them.

### 1.4 The rule and the training add up, once the draft has a temperature of its own

Under rule C draft and target draw on shared noise, each from its own distribution. Replay has always given the
draft the target's temperature. [`draft_temperature.py`](draft_temperature.py) sweeps the draft's from 0 to 1 on
flash-1's eval rollouts while the target's stays the rollout's. At 0 the draft puts all its mass on its top token
and rule C is rule A (the two agree at all 561,424 positions), so the sweep spans both rules. Tokens per pass at 4
drafted tokens, with the gain over today's mesh, the stock draft under rule A:

| eval | today: stock, rule A | stock, rule C at 1.0 | stock, rule C at its best | tuned, rule A | tuned, rule C at 1.0 | tuned, rule C at its best |
|---|---|---|---|---|---|---|
| default sampler | 2.632 | 2.553 (−3.0%) | 2.701 at 0.5 (+2.6%) | 2.676 (+1.7%) | 2.685 (+2.0%) | 2.752 at 0.6 (+4.6%) |
| thinking text | 2.445 | 2.407 (−1.6%) | 2.522 at 0.5 (+3.1%) | 2.593 (+6.1%) | 2.660 (+8.8%) | 2.709 at 0.7 (+10.8%) |
| card sampler (target at 0.7) | 2.817 | 2.781 at 0.7 (−1.3%) | 2.833 at 0.3 (+0.6%) | 2.863 (+1.6%) | 2.864 at 0.7 (+1.7%) | 2.882 at 0.3 (+2.3%) |

Tuned is flash-2's `lk-served` checkpoint. Its chosen checkpoint, from the standard loss, has at its best
temperatures 2.754 at 0.5 on the default sampler, 2.700 at 0.6 on thinking text and 2.885 at 0.3 on the card sampler:
level with `lk-served` in every row, where at 1.0 it trailed by 2.0% (2.633) and 2.2% (2.603).

- **Rule C pays without training.** With the stock draft drawn at 0.5 it yields 2.6% more than today on the default
  sampler and 3.1% more on thinking text. Flash-2's report read rule C as costing 3.0% with the stock draft; that
  holds only at a draft temperature of 1.0.
- **Training is worth about the same under either rule.** With each draft at its best temperature: +1.9% on the
  default sampler and +7.4% on thinking text under rule C, against +1.7% and +6.1% under rule A.
- **The two add up**: +4.6% and +10.8% over today's mesh.
- **The served loss was teaching a temperature.** Its lead over the standard loss under rule C is there at 1.0 and
  gone at each draft's best. It keeps one thing: its score is flatter around the optimum (2.732 to 2.752 from 0.3 to
  0.8 on the default sampler, where the standard loss runs from 2.708 to 2.754), which matters if the mesh sets one
  draft temperature for all traffic.
- **Rule B is behind both** as flash-2 measured it, at the target's temperature (2.503 and 2.439 for the tuned
  draft). It was not swept.

So neither the loss nor the rule decision holds up the training, and every rule C figure of flash-3 is given at the
draft's best temperature and against the stock draft at its best. On transfer text, measured only at the target's temperature so
far: +1.3% under rule A and +2.9% under rule C on the default sampler.

The gain is larger at longer drafts. `lk-served` over stock on greedy text: +2.0% at 4 drafted tokens, +2.9% at 8,
+3.5% at 16. On thinking text under rule C: +10.5%, +14.4%, +16.6%. On flash-1's ring times the best length is still
4 for every cell but one; a better draft moves it up.

## 2. The strategy

| lever | what the files and the literature say | what flash-3 does | what to expect |
|---|---|---|---|
| breadth of kinds | a source's first 25 to 70k tokens: +1.1 to +1.9% on its own text; an unseen source: half of a seen one (1.3) | 24 kinds from 14 sets instead of six from six, sampled across their own categories; twelve languages with 1,500 to 3,100 prompts each | new kinds go from about +1% to about +2% under rules G and A |
| formats the stock draft is far from | thinking text had the largest distance to the target (KL 0.98 against 0.73 to 0.83) and the largest gain | tool calls, system prompts, earlier turns as context, long inputs, three thinking efforts; thinking at 35% of rollouts | unknown: this is where a second case like thinking would be found |
| depth | +0.3 points a doubling over three doublings, under either reading (1.2) | up to 20M train tokens | +0.3 to +1.1 on the six old sources |
| the recipe at the new size | settled at 2.14M (1.1); the nearest published fine-tune of an already-aligned drafter runs one pass at 3e-6; longer runs want lower rates, not higher | one pass; 1e-6 and 4e-6 beside 2e-6; averaged weights; the standard loss and one of NVIDIA's as arms | tenths of a point |
| the draft's own temperature | measured (1.4): under rule C the stock draft is best at 0.5, 5.8% above its figure at the target's 1.0 and 2.6% above rule A; the tuned draft is best at 0.6 to 0.7 | every rule C figure at each draft's best temperature and against the stock draft at its best; the loss arms are compared there too | none from training: it is a setting. It moves the rule decision: rule C is worth 2.6 to 3.1% with the stock draft |
| what ships | measured (section 6): today's 4-bit file yields 1.2% fewer tokens per pass than the same weights in float32, and how the file is quantised moves it by more than a point | every final figure also through the file, against the file the mesh loads today; the export gets an importance matrix and today's mix of precisions | flash-2's gain survives whole, +1.36% over today's file; what more bits would add is the mesh's to weigh against draft time |
| the price of data | the recorder is bound by one CPU core while every GPU is under a quarter busy; per written token and slot the server runs an `exp` over all 248,320 logits and saves 230 MiB of slot state for a cache the recorder does not use (section 4) | a patch that gives the same log-probs bit for bit with a third of that work; `--cache-ram 0`; more slots; a machine with a faster core | about +20% from the patch on flash-1's machine; the rest is measured in the teacher's first hour |

**What the literature added on 2026-12-03** (a second pass over what the review could not have, primary sources
only; the review's own figures for NVIDIA's recipe were checked and stand):

- **NVIDIA's code is public and its rate does not carry over.** `tvd_deploy` is half the L1 distance between the
  target's stored top 20 and the draft's softmax cut to top-k 20 and top-p 0.95, plus the draft's mass outside the
  target's support, with no KL term; `tvd_ce` is 0.9 of that and 0.1 cross-entropy on the target's top token. The
  sweep's rates, an untuned baseline and any data-size ablation are published nowhere. In the released 0.8B, body
  weights of 0.0156 and above are 99.8 to 100% bit-identical to stock and those under 0.0078 are 95 to 100% changed:
  the pattern of training on parameters stored in bf16, where an Adam step under half a grid step rounds away. That
  reading is ours, from comparing the two files, and its cause is inferred. If it holds, 3e-5 and "learning rate
  worth around 10%" say which weights could move on that grid, and nothing about float32 weights like ours. Their
  step is also 18 times ours in loss positions, which by the square-root rule maps 3e-5 to 7e-6.
- **Low rates for a drafter that is already aligned.** The nearest recipe, a DFlash2 head for Qwen3.8-27B fine-tuned
  on 128,193 rows in one pass (2026-11-30), uses 3e-6 with a cosine and 4% of warm-up and gains 0.55% on SPEED-Bench
  and 2.47% in its domain. No recipe read uses layer-wise rates, averaged weights or a pull toward the start.
- **No learning curve exists yet** for aligning a pretrained standalone draft to a general target. Recent prompt
  pools are Open-PerfectBlend, Nemotron-PT-v2 and WildChat, prompts only, regenerated by the target.
- **A window loss is for sampled proposals.** An exact expected-accepted-length loss scores 4.792 against 4.740 for
  the single-step loss under sampled proposals and loses to it, 4.537 against 4.544, when the draft proposes its top
  token ([REAL](https://arxiv.org/abs/2611.14399)). It is not an arm here. No loss has been published for a coupled
  rule such as C.
- **The kernels.** The kit already runs `flash-linear-attention` 0.6.0; only the convolution falls back to PyTorch,
  and transformers can now load that kernel from the Hub without compiling. Two pitfalls for the trainer: version
  0.6.0's float32 gate gradient has a relative error of up to 1.9 under Triton's default float mode, cured by
  `TRITON_F32_DEFAULT=ieee` ([FLA 1802](https://github.com/fla-org/flash-linear-attention/issues/1802)), and its
  norm kernels recompile for each new batch size. Whether both pilots trained their gate parameters on that
  gradient is checked first (5.3).

**Not in flash-3**, and why:

- **More divergences under rules G and A, LoRA, a larger top K, the draft's own text as data.** The review's section 4
  stands, and flash-2 added token selection to that list.
- **A second pass.** It memorises (flash-2, section 6).
- **The vLLM fast path.** The FP8 weights are gated and are not the file the mesh serves; the recorder fix below is
  the cheaper way to more tokens.
- **Training a larger draft.** The stock Qwen3.5-2B is replayed once, untrained, to bound what size is worth
  (section 6). Training it is a different pilot.
- **The mesh's side**: rule C, the draft length, a ring. The projection uses flash-1's ring times.

## 3. The data

### 3.1 The sources

The manifest is built: `runs/flash-3/manifest/prompts.jsonl`, 102,620 lines, sha256 `0009b14d…5f37`, from
[`configs/prompts.flash3.yaml`](../../configs/prompts.flash3.yaml). It has 100,000 train prompts of 24 kinds from 14
public sets: the six of flash-1 and eighteen new ones from eight more sets. Every source is ungated, stored as
Parquet, pinned to a revision read from the Hub on 2026-12-03, and under a licence that allows this use; none is NC or
ND. The datasets' own answers are not used, except as the earlier turns of a conversation. Revisions, how each prompt
is taken, the candidates left out and why: [`data-sources.md`](data-sources.md).

| kind | set | what the prompt is | licence | share of train | prompts in the first 20,000 | median prompt, tokens |
|---|---|---|---|---|---|---|
| `ultrachat` | UltraChat 200k | the first user turn of a conversation | MIT | 7% | 1,423 | 100 |
| `magicoder` | Magicoder OSS-Instruct | a coding problem | MIT | 7% | 1,401 | 269 |
| `oasst2` | OpenAssistant oasst2 | the first message of a conversation | Apache-2.0 | 5% | 961 | 30 |
| `gsm8k` | GSM8K | a maths word problem | MIT | 5% | 1,049 | 67 |
| `dolly` | Dolly 15k | an instruction, after its context where it has one | CC-BY-SA-3.0 | 3% | 614 | 28 |
| `aya` | Aya | a prompt in one of 67 languages other than English | Apache-2.0 | 3% | 570 | 38 |
| `wildchat_en` | WildChat-1M | what people asked ChatGPT, in English; some keep their earlier turns | ODC-BY-1.0 | 6% | 1,297 | 149 |
| `wildchat_east` | WildChat-1M | the same in Chinese, Japanese, Korean and Vietnamese, about 1,500 each | ODC-BY-1.0 | 6% | 1,220 | 43 |
| `wildchat_west` | WildChat-1M | the same in Spanish, French, Portuguese and Italian | ODC-BY-1.0 | 6% | 1,146 | 46 |
| `wildchat_mid` | WildChat-1M | the same in Russian, German, Arabic and Turkish | ODC-BY-1.0 | 6% | 1,175 | 74 |
| `nemotron_tool` | Nemotron-PT-v1 | a request with the tools on offer listed in the system message | CC-BY-4.0 | 5% | 1,035 | 680 |
| `nemotron_stem` | Nemotron-PT-v1 | a science question, mostly multiple choice | CC-BY-4.0 | 4.5% | 878 | 188 |
| `agentinstruct_code` | AgentInstruct | code in many languages to trace, debug, edit or explain | CDLA-Permissive-2.0 | 4.5% | 895 | 444 |
| `text_to_sql` | synthetic_text_to_sql | a schema with data, and a question to answer in SQL | Apache-2.0 | 3% | 602 | 142 |
| `numinamath` | NuminaMath-CoT | a competition maths problem | Apache-2.0 | 5% | 981 | 99 |
| `agentinstruct_logic` | AgentInstruct | a puzzle or an analytical reasoning task | CDLA-Permissive-2.0 | 2.5% | 493 | 195 |
| `agentinstruct_rc` | AgentInstruct | questions on a supplied web text | CDLA-Permissive-2.0 | 3% | 597 | 822 |
| `rag12000` | rag-dataset-12000 | a document and a question to answer from it | Apache-2.0 | 2.5% | 515 | 816 |
| `billsum` | BillSum | a US bill to summarise | CC0-1.0 | 2.5% | 501 | 1,761 |
| `systemchats` | smoltalk | a conversation under a persona or a rule in the system prompt | Apache-2.0 | 3% | 578 | 58 |
| `smol_constraints` | smoltalk | a request with rules for the form of the answer | Apache-2.0 | 2.5% | 501 | 77 |
| `smol_rewrite` | smoltalk | a text to rewrite as its system prompt says | Apache-2.0 | 2.5% | 499 | 179 |
| `agentinstruct_creative` | AgentInstruct | a creative or professional piece to write | CDLA-Permissive-2.0 | 3% | 584 | 266 |
| `agentinstruct_edit` | AgentInstruct | a supplied text to edit, restyle or annotate | CDLA-Permissive-2.0 | 2.5% | 485 | 998 |

### 3.2 The mix

- **The six old kinds keep 30%.** Their eval exists in flash-1's rollouts, so the new eval holds new kinds only.
- **Real traffic is 24%**: WildChat, 6% in English and 18% spread evenly over twelve other languages. In all, 24.0% of
  train prompts are not in English, and each of the twelve languages has 1,457 to 3,137 of them. Aya stays as it
  was, 3% over 67 languages, for continuity.
- **Formats flash-1 had none of**: tool lists in the system message (5%), system prompts and personas (3%, and half
  of the reading tasks), constraints on the form of the answer (2.5%), earlier turns as context (9 to 17% of the
  WildChat and system-prompt kinds).
- **Long inputs are 8%**: reading and answering from a document, and bills to summarise, whose median prompt is
  1,761 tokens. The trainer needs 4,096 input tokens for them (5.1).
- **Code is 14.5%** with Magicoder, in many languages and with SQL; **maths and logic 12.5%** with GSM8K.
- **No new kind has under 2.5% or over 6%**, and sets with a category column are sampled evenly across it. The first
  20,000 train prompts, about 10M tokens, hold 485 to 1,423 of every kind: 250,000 to 740,000 tokens each, past the
  steep part of section 1.3 for all of them.

**What it lacks.** No source of translation requests as such, and medicine, law and finance only through the science
questions, the bills and WildChat: no ungated Parquet set for them passed the checks. Hindi is not among the twelve
languages; WildChat-1M has too little of it. The tool-calling kind keeps the first user turn only, so no history of
tool results.

**Left out because their terms are yours to accept** (gated on the Hub): Nemotron-Post-Training-Dataset-v2, which is
the pool NVIDIA's recipe used and has the multilingual split that v1 lacks; Infinity-Instruct;
xlam-function-calling-60k; LMSYS-Chat-1M.

### 3.3 Sampler settings

| written under | sampler | flash-1, share of train rollouts | flash-3 |
|---|---|---|---|
| `mesh-default` | temperature 1.0, top-p 0.95, top-k 20 | 60% | 45% |
| `thinking`, at low, medium or xhigh effort | the same, thinking on | 20% | 35% |
| `greedy` | temperature 0 | 10% | 10% |
| `card-instruct` | temperature 0.7, top-p 0.8, top-k 20 | 10% | 10% |

Thinking is Flash-Next's default mode and the text where the draft gains most. Thinking replies are longer, so 35%
of rollouts is about 42% of tokens. The share is yours to set (section 10).

### 3.4 Splits, and what is reused

| set | prompts | recorded | used for |
|---|---|---|---|
| old train | 4,000 of the six old sources, 2.14M tokens | exists (flash-1) | trained on, with the new |
| old eval | 599 of the six old sources, 1,654 rollouts | exists (flash-1) | continuity with both pilots: 800 rollouts select as before, 398 check |
| old transfer | 200 CNN/DailyMail articles, 544 rollouts | exists (flash-1) | the gate's transfer figure, for continuity; with bills to summarise in train it is no longer an unseen kind of task |
| train | 100,000 prompts across all 24 kinds; the budget cuts the list short | flash-3 | training |
| eval | 480 prompts of the eighteen new kinds, 1,321 rollouts | flash-3 | breadth: half selects with the old 800, half checks |
| test | 320 prompts across all 24 kinds, 899 rollouts | flash-3 | the final figure; it chooses nothing |
| transfer | 150 questions about a table given as JSON (WikiTableQuestions), 400 rollouts | flash-3 | whether the gain reaches a kind the draft has not seen |

No new train prompt equals a prompt of flash-1's eval or transfer sets, no new held-out prompt equals one of
flash-1's recorded train prompts, and the new manifest has no prompt twice (all three by normalised text). A prefix of
the train list is a fair sample of all of it, so the recording can stop anywhere.

## 4. Recording

The teacher serves what flash-1's did: the Q4_K_M file the mesh serves, llama.cpp at the pinned tag with the kit's
patches, 40 log-probabilities for every written token, at most 1,024 written tokens, as many requests in flight as
the calibration finds best.

**It is rented.** You approved $45 with a stop at $55 on 2026-12-03, and the machine was rented at 21:10:41: two RTX
PRO 6000 Blackwell (97 GB each) with a Threadripper PRO 7965WX in Illinois, $2.2815 an hour, instance 63946534,
label `draft-flash-3-teacher`. The account's credit was $53.84 with credit-only billing, so the stop is set at
$51.30 and not $55: the run cannot outlast the credit.

**The recorder.** Flash-1 recorded 150 tokens a second with every GPU under a quarter busy. Its server spends, once
per written token and per slot and on one thread, 2.5 ms: the sampler's pass over the 248,320 logits, and then for
the 40 log-probabilities a new array, a partial sort, and an `exp` and a division over the whole vocabulary. That
is 40% of a step at 32 slots; four GPUs taking turns are most of the rest. Three changes, each tested on this Mac
before the rental:

- **`infra/llama-server-topn.patch`** takes `exp` only of the terms that can change a float sum that is already at
  least 1 (those within 17 of the top logit) and fills in the probabilities of the top 40 and the written token
  only. On 24 prompts under three sampler settings, 17,019 positions, the written ids, the top-40 ids and every
  log-prob equal the unpatched build's, with a largest difference of 0, and six whole responses are byte-identical.
  The log-prob path falls from 0.64 to 0.30 ms a token on an M1 Pro: +11% throughput at 32 requests there, and an
  estimated +13% to +27% on flash-1's machine. The first idea, that a full sort was the cost, was wrong: at the
  pinned tag the sort is already partial.
- **`--cache-ram 0`** on the server line. The server was saving every finished slot's state (230 MiB, 0.1 s) into a
  prompt cache although the recorder sends `cache_prompt: false`: 2.6% of flash-1's recording, and with 64 slots a
  save of every idle slot at every launch. That, and not the slots, is why 64 measured slower than 32 in flash-1;
  in steady state they gave 183 tokens a second against 162.
- **A faster core.** Flash-1's machine was on offer again at $1.94 (four L40S, a Xeon Gold 6430). The one rented
  costs 18% more for about 1.6 times the single-thread speed, and has two faster GPUs in series where there were
  four.

Not tested before the rental: the patch under Linux, GCC and CUDA (its own lines compile under GCC 16 to the same
bits), and `--cache-ram 0` with 64 or more slots on the real model. The calibration in the teacher's first hour
measures both, and the recorder's own checks run on every response.

**The budget is in dollars, with a cap in tokens, and it is enforced by the clock.** Record until 20M train tokens
or $45 of teacher time, whichever comes first. At $2.2815 an hour that is three times in
`runs/flash-3/budget.env`:

| | local time, 4 December | at | what happens |
|---|---|---|---|
| `UNTIL` | 16:18 | $43.60 | the recorder starts no shard that would end later (`draftkit teacher rollout --until`) |
| `STOP_AT` | 17:24 | $46.10 | the release runs even if the recorder has not ended: pull, checksums, destroy |
| `HARD_AT` | 19:10 | $50.20, and $51.30 half an hour later | if its files are still not verified at home, the machine is stopped after one more pull: its GPUs are no longer billed and its disk is kept |
| on the machine | 19:30 | | the machine stops itself with its own key, if this Mac has not released it |

What $45 buys depends on a speed the first hour measures:

| at | bring-up and release | held-out sets, 1.44M tokens | train tokens for $45 |
|---|---|---|---|
| 150 tokens/s, flash-1's | 1.9 h | 2.7 h | 8.2M |
| 180, the patch alone at its estimate | 1.9 h | 2.2 h | 10.1M |
| 400, if the slots and the core give what their arithmetic suggests | 1.9 h | 1.0 h | 20M, the cap, for $38 |
| **335, measured** on this teacher's first three held-out shards with 96 slots | 1.0 h, as it turned out | 1.2 h | 20M, the cap, at about 15:30 for about $43 |

The calibration gave 265.5, 243.0 and 301.8 tokens a second at 32, 64 and 96 requests in flight, each over twice as
many requests of 256 tokens, and G2 passes with raw log-probs (slope 1.0). In steady state the first shards ran at
327, 338 and 338: 2.2 times flash-1's 150.

**Order.** G0 on the downloaded files; the calibration (G2) at 1 to 64 requests; a continuity check; the held-out
sets (eval, test, transfer); then train prompts in manifest order.

**The continuity check.** A hundred of flash-1's greedy eval prompts were written again with their seeds before
anything else. The rendered prompts are identical. The written ids are identical in 34 of the 100 rollouts, and the
others part ways on average half-way through: greedy text is not reproducible token for token on this engine when
the batch changes, as the rehearsal found. Where the ids agree, the recorded top log-prob differs by 0.011 on average
(0.165 at the 99th percentile), the size flash-1 saw between two calls of its own. The stock draft's top token is
accepted at 74.8% of the new positions against 75.7% of the old, 0.85 points lower, and its tokens per pass at 4
are 2.901 against 2.949. Two points was the threshold set beforehand, and a hundred rollouts resolve about one. Old
and new recordings are mixed; the difference is small against the threshold and not small against the gains this
pilot is after, so each held-out set is only ever compared with itself, tuned against stock on the same rollouts,
and the old eval's stock score is not carried over to the new sets.

**The release was chained at the start.** `infra/release.sh flash-3 teacher` runs in the background on this Mac
with `STOP_AT` and `HARD_AT`: it waits for the pilot's last line or the clock, pulls, checks every checksum and
destroys the machine. `infra/sync_pull.sh` brings the shards home every 15 minutes meanwhile. Flash-2's release
was left to a later turn and waited 7.6 hours for an approval. Both jobs run under `caffeinate`: the Mac should
stay on power with its lid open until the machine is gone.

**Nothing is destroyed unverified.** From 22:20 to 22:26 on the first evening this Mac could not reach vast.ai's
ssh proxies, while the API answered and the recording went on. A release in such a window would have destroyed a
machine whose files were not home. So at `HARD_AT` the machine is now stopped, not destroyed, unless its files have
been verified here (`infra/vast.sh stop`), and a job on the machine itself stops it at 19:30 with the key vast.ai
gives every instance for that, in case this Mac is asleep or offline. A stopped machine bills its disk only, a few
dollars a day, until its files are fetched and it is destroyed.

## 5. The fine-tune

### 5.1 The base recipe

| | flash-2 | flash-3 | why |
|---|---|---|---|
| passes | two | one | the second memorised; with 5 to 10 times the text, one pass is 2,700 to 4,900 steps |
| loss | the mix; `lk-served` as an arm | `lk-served`; the mix as an arm | level at each draft's best temperature (1.4); `lk-served` is the flatter around it |
| rate | 2e-6 chosen of 1e-6 to 1.6e-5 | 2e-6, with 1e-6 and 4e-6 | five to ten times the steps: published practice and theory both say the rate does not rise with them |
| step, warm-up, schedule | 4,500 loss positions in one batch; 100 steps; cosine to zero | the same | settled |
| embedding table | frozen | frozen | 1.1 |
| weights scored | the step's | the step's and a running average of them (decay 0.999) | noise in the weights: every run fixes about 3 positions in 100 and breaks about 2 |
| input length | 2,048 tokens | 4,096, with a cap on input tokens per batch; a batch runs as three forwards of rollouts of similar length | the new sources have long prompts; a batch is counted in loss positions today, and as one padded tensor it would be half padding (5.4) |
| checkpoints | float32, the best kept | float32, the last step and its average kept for every arm | nothing is chosen on eval |
| scored at a checkpoint | 800 old selection rollouts | those, the new eval's selecting half, and thinking text, each on its own | breadth has to show somewhere |

### 5.2 The arms

T is the number of train tokens the six old kinds have in all (flash-1's 2.14M plus their share of the new
recording): 5M to 8M.

| arm | what changes | what it settles | train tokens |
|---|---|---|---|
| baselines | no training: the stock draft and flash-2's `lk-served` and chosen checkpoints over every new held-out set, done (5.5); the stock Qwen3.5-2B over all of them, on a trainer | what breadth has to beat; what a larger draft is worth untrained | none |
| 1 | `lk-served` at 2e-6 | the reference: broader and deeper data, flash-2's recipe | all |
| 2 | the mix at 2e-6 | whether the two losses stay level at the new size, under rule A and at their best temperatures under C | all |
| 3, 4 | `lk-served` at 1e-6 and at 4e-6 | where the best rate is at five to ten times the steps | all |
| 5 | 0.9 total variation and 0.1 cross-entropy on the target's top token (NVIDIA's `tvd_ce`) | a term aimed at the top token, which is what both rules read once the temperature is a setting | half |
| 6 | arm 8 without thinking text | what thinking text gives or costs ordinary text | T |
| 7 | the six old kinds only | breadth at equal tokens, read against arm 8 on the new eval | T |
| 8 | all 24 kinds, a random draw of T tokens | | T |
| final | the best of arms 1 to 5: its last step and its averaged weights, exported to GGUF | what would ship | |

The learning curve needs no arm. Every batch of a single pass is new text, so arm 1's checkpoints, read on the
averaged weights, are the curve from 0.5M tokens to the full size, by source; flash-2's four sizes extend it
downward on the old sources. Arms 7 and 8 give two points that do not share a schedule.

### 5.3 The kit before a trainer is rented

Each is small. On your word for the trainers they were written and tested on the night of 3 December
(`configs/train.flash3.yaml` holds the arms; the real stock model ran three steps of arm 1 on this Mac end to end),
and the GGUF tool and the padding fix of 5.4 the morning after: 58 tests, one of which needs the model and a built
llama.cpp. One is not: the convolution's Hub kernel, which could not be tried here and is worth about a tenth of the
speed.

- Train rollouts from two runs in one set, with a filter by source or profile and a cap in tokens (arms 6 to 8).
- A running average of the trained weights, scored and saved beside the last step. As built it averages about the
  last tenth of the steps so far. Arm 1 also keeps the average of each checkpoint until the pilot has replayed it
  over every held-out set: that is the learning curve by source.
- A cap on input tokens per batch, and `seq_len: 4096`.
- A checkpoint's row per held-out set and for thinking text.
- One loss: total variation is a setting of `served_loss` (a large `eta`); the cross-entropy term is one line
  beside it.
- A draft temperature in replay: the draft's served distribution at a temperature of its own, 0 to 1. The sweep runs
  on this Mac from flash-1's rollouts.
- `TRITON_F32_DEFAULT=ieee` in the trainer's bootstrap, and one batch's gradients for the gate parameters compared
  with the PyTorch path. If they differ, flash-2's recipe on flash-1's data runs once more with the flag ($0.30): that
  is then the reference for everything else.
- The convolution's kernel from the Hub (`use_kernels=True`), with loss positions per second before and after. Both
  pilots trained at 2,700 with the convolution on the reference path.
- A tool that runs a GGUF over recorded text on llama.cpp and writes its top 20 per position
  (`infra/gguf_topk.cpp`, built against the pinned llama.cpp; `draftkit replay --draft <file>.gguf` reads those in
  place of a checkpoint). Checked on the stock draft's bf16 file against PyTorch on 40 rollouts: the same top token
  at 99.76% of 24,158 positions, the top logit 0.012 apart, acceptance 69.94% against 69.92%.
- A batch as three forwards (`forward_parts: 3`, section 5.4), with a test that the loss and every gradient are what
  one padded tensor gives.
- `draftkit export --calib <train rollouts>`: the Q4_K_M file with an importance matrix of train text and the mix of
  precisions of the file the mesh loads today (section 6). It stops if the mix does not change the 59 tensors it
  names at the pinned model and tag.
- Done on 2026-12-03 for the recording: `infra/pilot.sh` takes the held-out splits, the run's config and a
  deadline and records the continuity file first; `draftkit teacher rollout --until`; `infra/release.sh` with
  `STOP_AT` and `HARD_AT`; `infra/vast.sh stop`; the two server changes of section 4. 46 tests pass.

### 5.4 Time and memory

One pass over 22M tokens is about 5,000 steps. Flash-2 ran 2,700 loss positions a second on an RTX 5000 Ada, and
its batches, one padded tensor each, held 2.33 input tokens per loss position where the text has 1.29: about 6,300
input tokens a second. The new kinds have long prompts next to short ones. Measured on the first 6.7M tokens of the
recording with flash-1's 2.1M, one padded tensor per batch would hold 3.05 input tokens per loss position where the
text has 1.53: half of the work would be padding, and a pass would take 3.0 hours. So a batch now runs as three
forwards of rollouts of similar length, which is the same step (the gradients are tested equal) at 1.86 input
tokens per position: a pass in about 2.1 hours if small forwards cost 15% of the speed, which is not measured.
Eleven checkpoints of about two minutes add a third of an hour to an arm.

The arms are about five and a half passes over everything in all. Two trainers run them in about 9.5 and 8 hours:
arms 1, 7, 3 and 5 on one, with the baselines and arm 1's checkpoint replays, and arms 8, 2, 6 and 4 on the other.
Flash-2 held 21.7 GiB with forwards of up to 22,000 input tokens. The largest forward is now 8,100 and the running
average adds 2.2 GiB: about 19 GiB expected, not measured, so the trainers are rented with 32 GB cards or larger.
Both figures are measured on the trainer in three minutes before its arms start
([`step_timing.py`](step_timing.py)); if three forwards are not the faster, `forward_parts` goes back to 1.

### 5.5 The baselines, measured

Flash-2's two checkpoints, trained on the six old kinds only, over the new held-out sets as they came home (this
Mac, float32; [`analysis.py`](analysis.py)). Tokens per pass at 4 drafted tokens against the stock draft on the same
rollouts; the thinking columns are `lk-served`'s:

| set | stock, rules G and A | `lk-served` | chosen (standard loss) | thinking text, rule A | thinking text, rule C, each draft at its best temperature |
|---|---|---|---|---|---|
| new test, all 24 kinds, 899 rollouts | 2.780 | +1.11% [0.92, 1.31] | +1.08% [0.89, 1.29] | +5.5% | +7.1% |
| new eval, its checking half, the 18 new kinds | 2.825 | +1.01% [0.79, 1.23] | +0.88% [0.67, 1.08] | +5.4% | +7.0% |
| new transfer, questions about a table, 400 rollouts | 3.942 | +0.27% [−0.17, 0.72] | +0.55% [0.10, 1.04] | +8.1% | +10.6% |

- **The six old kinds already reach the new ones, at about half strength.** By source on test, fifteen of the
  eighteen new kinds gain 0.6 to 1.8% and three read below zero inside wide intervals (science multiple choice,
  answers under a constraint, answering from a document; 16 to 28 rollouts each). The six trained-on kinds gain 1.4
  to 3.0%. That is section 1.3's point between seen and unseen, on eighteen kinds where it had one. **Arm 8 has to
  beat +1.0% on the new eval**, and arm 7, the old six with more tokens, is the bar at equal tokens.
- **Tables are the hard case**: +0.3 to +0.5% on text the stock draft already predicts well, 3.94 tokens per pass.
- **Thinking carries over whole**: +5.4 to +8.1% under rule A on kinds the draft never trained on.
- **The rule C finding of 1.4 holds on the new text.** The stock draft is best at a temperature of 0.5 on every
  new set, the tuned at 0.6 to 0.7. Rule C alone, with the stock draft at 0.5, is worth 3.4% over today's mesh on
  the default sampler and 3.4% on thinking text on the new test set; with flash-2's training, 4.5% and 10.7%.
- **Averaging two runs is worth 0.15 points, and a longer step nothing.** The mean of the two checkpoints' top-20
  logits, a first-order stand-in for averaged weights, has 2.680 tokens per pass on flash-1's eval on the default
  sampler under rule A, where each has 2.676. Moving further along the fine-tune's own direction is worse at every
  factor tried (0.5, 1.5, 2 and 3 times the tuned draft's change from stock). So the step size is about right, and
  the average of the arms' final weights is a free check at home, not an arm.

## 6. Scoring

**The sets** are those of section 3.4. A checkpoint is read on the old selection rollouts and the selecting half of
the new eval. The final figures come from sets that chose nothing: test, the checking halves, both transfer sets.
Each is given under rules G and A and under rule C, by profile and by source, with intervals from resampling
rollouts, as in flash-2's report.

**Nothing is chosen on eval.** An arm's result is its last step's averaged weights. In a single pass there is no
best-of-eleven to flatter; flash-2's kept steps differed between two orders of the same data for the same score.

**What ships.** The final weights are exported and replayed through llama.cpp on test and on the old sets, as the
stock draft and flash-2's `lk-served` checkpoint were on 4 December (`infra/gguf_topk.cpp`, llama.cpp at the pinned
tag, on this Mac). Tokens per pass at 4 drafted tokens under rules G and A on the new test set, against the file
the mesh loads today, bartowski's Q4_K_M of the stock draft:

| file | MB | stock draft | flash-2's checkpoint | flash-2 over stock, same kind of file | flash-2 on flash-1's eval | flash-2 on flash-1's transfer |
|---|---|---|---|---|---|---|
| the weights in float32, in PyTorch | | +1.23% [1.06, 1.39] | +2.35% [2.14, 2.57] | +1.11% [0.92, 1.31] | +3.32% [2.98, 3.65] | +2.42% [2.07, 2.80] |
| bf16, the export before any quantising | 1,517 | +1.24% [1.07, 1.40] | +2.37% [2.16, 2.58] | +1.12% [0.93, 1.32] | +3.31% [2.96, 3.64] | +2.47% [2.12, 2.83] |
| Q8_0 | 812 | +1.22% [1.05, 1.38] | +2.34% [2.13, 2.55] | +1.11% [0.92, 1.30] | +3.35% [3.01, 3.68] | +2.47% [2.13, 2.83] |
| Q4_K_M with a matrix and today's mix: the kit's export now | 568 | +0.24% [0.12, 0.36] | +1.36% [1.14, 1.58] | +1.11% [0.90, 1.34] | +2.12% [1.80, 2.42] | +1.66% [1.32, 2.01] |
| Q4_K_M with a matrix | 535 | −0.24% [−0.39, −0.10] | +1.01% [0.78, 1.24] | +1.25% [1.03, 1.48] | +1.48% [1.19, 1.78] | +1.28% [0.91, 1.65] |
| a plain Q4_K_M: the kit's export until now | 535 | −1.24% [−1.42, −1.06] | +0.24% [−0.01, 0.48] | +1.49% [1.29, 1.71] | +0.87% [0.56, 1.18] | +0.55% [0.18, 0.96] |
| today's file | 580 | 0 | | | | |

- **Four bits cost what training gained, and eight cost nothing.** Today's file yields 1.2% fewer tokens per pass
  than the same weights in float32, and flash-2's training gained 1.1% on this set. On flash-1's eval and transfer
  it is 1.3% and 1.1% under. The Q8_0 and bf16 files are within 0.05% of the float32 weights for either draft on
  all three sets.
- **The gain survives the file.** File against file of the same kind it is 1.1 to 1.5% on test, where the float32
  weights have 1.11%, and with today's mix 1.89% on flash-1's eval and 1.52% on its transfer set, where they have
  2.01% and 1.29%. Against today's file the kit's export of flash-2's checkpoint has +1.36% on test, +2.12% on
  flash-1's eval and +1.66% on its transfer set; thinking text gains 5.6%, 6.0% and 7.3%.
- **How the file is made is worth more than a point.** Today's file is not what `llama-quantize … Q4_K_M` writes
  at the pinned tag. Another version of the converter made it, with another tensor layout; it was quantised with an
  importance matrix; and it keeps the recurrent layers' decay and write weights in float32, their projections at 6
  bits, half of their outputs at 8 and the attention layers' keys and outputs at 5. A plain Q4_K_M of the stock
  draft, which is what the kit exported until 4 December, loses 2.4% to its float32 weights, twice what today's
  file loses. The matrix brings back 1.0 point of that and the mix another 0.5; for flash-2's checkpoint they
  bring back 0.8 and 0.35. Exported the old way, flash-2's checkpoint would have reached the mesh 0.24% above today's file on test
  [−0.01, 0.48], 0.87% on flash-1's eval and 0.55% on its transfer set: half of its gain or less.
  `draftkit export --calib <train rollouts>` now makes the file as today's was made: a matrix of 400,000 tokens of
  text the target wrote, and that mix (`infra/q4-mesh.types`). The stock draft exported that way is 0.24% above
  today's file, in 2% fewer bytes. Run again through the kit's command, with another draw of calibration text, it
  is 0.25% above [0.12, 0.39].
- **G4's quantisation check cannot pass at 4 bits.** It asks that the Q4_K_M file pick the bf16 file's top token at
  99% of positions. A plain Q4_K_M does at 90.1%, the kit's export now at 93.1%, and today's file at about 93%
  (92.9% against the float32 weights on 20 rollouts). The check that matters is the replay against today's file.
- **What follows.** The final weights are exported with `--calib`, and the figure that counts is the one against
  today's file. Eight bits would recover what four cost: as a Q8_0 file flash-2's checkpoint is 2.34% above
  today's file on test, 3.35% on flash-1's eval and 2.47% on its transfer set, which is 1.0, 1.2 and 0.8% more
  tokens per pass than the 4-bit export. The file is 40% larger than today's, and the price is the draft's time
  per token. On flash-1's ring a round of 4 drafted tokens is a pass of 112.6 ms and four draft steps of 4.38 ms,
  so 1% more tokens per pass is paid for by a draft step up to 7% (0.3 ms) slower and lost beyond it. Nobody has
  timed a Q8_0 draft on the head's card. That trade is the mesh's to measure.

**The draft's temperature.** Done for the stock draft and flash-2's checkpoints on flash-1's eval rollouts (1.4).
Every checkpoint of flash-3 is swept the same way, on every held-out set, and every rule C figure is given at the
draft's best temperature and against the stock draft at its best. The best temperature is chosen on the selecting
rollouts and reported on the others.

**Bounds.** Three, none of them training:

- **The stock Qwen3.5-2B** over every held-out set (minutes on a trainer). If an untrained 2B is further above the
  0.8B than training has taken the 0.8B, that is the next question, not more data.
- **The target's own MTP head.** A vendor's card for a trained head drafter
  ([incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2), 2026-10-19) gives,
  at the recommended sampler, xhigh effort and 3 drafted tokens, 2.50 to 3.08 tokens per pass for the MTP head and
  2.83 to 3.26 for the trained head over five benchmarks. On our thinking text the 0.8B has 2.28 (stock) and 2.39
  (tuned) at 3 drafted tokens under rule A. Other prompts, another engine and a vendor's own numbers: not a
  like-for-like comparison, and large enough to matter anyway. The kit's level 2 has an MTP arm that measures it on
  our prompts with about an hour of the teacher. It is not in the approved budget; it could be added at the end of
  the recording (section 10).
- **The engine.** llama.cpp still runs an external draft against a hybrid target in checkpoint mode
  ([issue 32776](https://github.com/ggml-org/llama.cpp/issues/32776), open). That is the single-machine case and not
  the mesh's, where a pass costs 93 ms whatever the draft.

## 7. Gates, and what follows

Projections from flash-2's slopes of 0.23 and 0.32 points a doubling (its section 7), for 10M and 20M new train
tokens. They are arithmetic on three doublings, not results. Each row is the tuned draft against the stock draft
under the same rule; against today's mesh, rule C at the draft's best temperature adds another 2.6% on the default
sampler and 3.1% on thinking text to either draft:

| reading | today | flash-3, projected | gate |
|---|---|---|---|
| old eval, rules G and A | +1.85% | +2.1% to +2.9% | +10% |
| old eval, default sampler, rule C with each draft at its best temperature | +1.9% | +2.2% to +3.0% | |
| new kinds, rules G and A | +1.0%, measured on the new eval (5.5) | +1.7% to +2.6% | |
| old transfer, rules G and A | +1.29% | +1.4% to +2.0% | +5% |
| thinking text, rule C with each draft at its best temperature | +7.4% | +7.4% to +9% | |

| question | read on | it holds if | then |
|---|---|---|---|
| G3 (a), as written | old eval and old transfer, rules G and A | +10% and +5% | reported; expected to fail |
| does breadth pay? | new eval: all 24 kinds against the old six at equal tokens (arms 8 and 7) | at least +0.5 points; the noise is 0.1 | the gain by source sets how any later recording is spread |
| does depth pay? | test, across the pass of arm 1, with flash-2's four sizes | above 0.5 points a doubling under the rule the mesh runs | below it nothing more is recorded: a doubling costs more than it returns |
| does it survive shipping? | test, the final weights as Q4_K_M and as Q8_0 | at least 80% of the float32 gain | flash-2's checkpoint keeps all of its gain as a 4-bit file (section 6); if the final weights do not, the draft ships as Q8_0 |
| speed, G3 (b) | flash-1's ring times, the final weights | 1.2× the no-draft speed, and above the stock draft's 1.89× | it passes with the stock draft already; the figure is what training adds |

**After flash-3** there are three ends. If breadth pays and the gain survives the file, the final checkpoint is the
draft, for whichever rule the mesh runs. If depth also pays, a full run is priced from the slope and the measured
price of a token. If neither shows, training stops here for good, and what is left is the mesh's: rule C, the draft
length, the precision the draft is served at.

## 8. Cost and time

| rented | machine | hours | expected | stop at |
|---|---|---|---|---|
| teacher | 2 GPUs of 97 GB at $2.28/h, rented 2026-12-03 21:10 | 19.7 | $45 | $51.30, the account's credit being $53.84 |
| trainers | 2 × one GPU of 32 GB or more, about $0.42/h | about 9.5 and 8 (13 each before the padding fix of 5.4) | $11 approved, about $8 expected | $16 |
| disk and traffic | billed apart | | about $2 | |
| all | | | about $58 | $69 |

| hours from the rental | |
|---|---|
| 0 to 1.5 | the teacher comes up: image, llama.cpp, 120 GB of model in ranges, G0, the calibration, the continuity check |
| 1.5 to 19.1 | the held-out sets, then train prompts until 16:18 on 4 December; shards come home every 15 minutes |
| 19.1 to 19.7 | the release: pull, checksums, destroy, from the background job |
| after the release | two trainers for about 9.5 and 8 hours, approved on 3 December: baselines and the arms |
| then, about 9 hours | here: the GGUF replays, the analysis, the report and its page |

The kit changes of 5.3 and the stock draft's GGUF row are made while the teacher records.

## 9. What could go wrong

- **The slope does not hold at ten times the data, or the new mix trains differently.** That is what the pilot is
  for. Arm 1 against flash-2's own checkpoint on the old eval says which within the first hour of training.
- **Old and new recordings differ.** The continuity check of section 4, before any budget is spent on train prompts.
- **The recorder fix changes what is recorded.** It is checked on this Mac against the unpatched build, and the
  recorder's own checks run on every response. If the teacher's calibration disagrees with the Mac's, the run goes on
  unpatched and the budget buys 9M tokens.
- **Long prompts on the trainer.** A batch is counted in loss positions, so forty short answers to long documents
  would be one batch. The cap on input tokens is in 5.3.
- **Real users' prompts.** The filters that come with the data (toxicity and redaction flags) are applied, and the
  rollouts stay on your drives. Only weights would be published; the sources that ask for attribution are listed in
  `data-sources.md` for the model card.
- **The machine.** Offers last minutes and prices move: `MAX_DPH` holds the agreed price. A host that disappears
  takes at most 15 minutes of shards with it.
- **The stop.** The recorder has its deadline, the release is waiting with its two times, and the machine stops
  itself at 19:30 if this Mac has not released it, so $51 does not depend on anyone being at the keyboard or on
  this Mac. The self-stop was verified with a read-only call under the instance's own key; the stop call itself
  cannot be tried without stopping the machine.

## 10. Yours to decide

1. **The trainers.** Decided on 3 December: about $11 for two with a stop at $16, and the credit is topped up.
   They are rented when the teacher's files are verified at home.
2. **How much of the mesh's traffic thinks.** It sets the thinking share of the recording (35% of rollouts proposed)
   and how the final figure is weighted.
3. **The gate.** +10% under rules G and A is not a figure this pilot can reach. Section 7's four questions are
   proposed in its place.
4. **The acceptance rule.** Nothing in flash-3 waits for it, but the sweep of section 1.4 changes what it is worth:
   rule C with the draft drawn at about half the target's temperature gives 2.6 to 3.1% with the stock draft and no
   training, and adds to what training gives. It needs a new Pick in the mesh, which draws other tokens than today
   for the same seed. Rule B can be dropped.
5. **The MTP head on our prompts.** About an hour of the teacher at the end of the recording, about $2, inside the
   stop but not in what you approved.
6. **Where the draft lives in public**, open since the first plan.
7. **Four gated prompt sets**, left out of the manifest: Nemotron-Post-Training-Dataset-v2, Infinity-Instruct,
   xlam-function-calling-60k and LMSYS-Chat-1M (section 3.2).
8. **Four bits or eight.** As a Q8_0 file the draft yields about 1% more tokens per pass than as the 4-bit export
   and loses nothing to its float32 weights (section 6). The file is 40% larger, and it is the faster draft only if
   its step on the head's card is less than 7% slower than today's 4.38 ms. A few minutes of a ring would settle
   it; flash-3 rents none.

## 11. Run book

Stage 0, here, done on 2026-12-03 (section 3):

```sh
uv run draftkit prompts build configs/prompts.flash3.yaml --out runs/flash-3/manifest/prompts.jsonl \
  --model-dir ../splitmeshai/models/Qwen3.8-Flash-Next-Q4_K_M
```

The teacher, as it was run on 2026-12-03. The price was agreed beforehand, so `MAX_DPH` leaves out dearer offers,
and `MACHINE` names the one chosen for its CPU:

```sh
MACHINE=153399 MAX_DPH=2.30 infra/vast.sh rent teacher flash-3   # shows the offer and its price, asks, rents, bootstraps
source runs/flash-3/budget.env                                    # T0, P, UNTIL, STOP_AT, HARD_AT from the rent event and the price
nohup caffeinate -i infra/sync_pull.sh flash-3 > runs/flash-3/sync.log 2>&1 &
STOP_AT=$STOP_AT HARD_AT=$HARD_AT nohup caffeinate -i infra/release.sh flash-3 teacher > runs/flash-3/release-teacher.log 2>&1 &
infra/vast.sh ssh flash-3 teacher "SLOTS=32,64,96 HELD=eval,test,transfer RUN_CONFIG=configs/run.flash3.yaml TOKENS=20e6 UNTIL=$UNTIL \
  nohup bash /workspace/draft/infra/pilot.sh teacher > /workspace/run/pilot.log 2>&1 < /dev/null &"
```

`infra/pilot.sh teacher` runs G0, the calibration, the continuity check, the held-out splits and the train rollout
up to `UNTIL`.

The trainers, once the teacher's files are verified at home. Two machines with a card of 32 GB or more each, each
with its own clock: $5.50 approved and $8 at the stop. An arm is trained and then replayed before the next begins, so the order
of the arms is the order of what matters if a clock stops a machine:

```sh
GPU_RAM=30000 MAX_DPH=0.70 infra/vast.sh rent trainer flash-3
GPU_RAM=30000 MAX_DPH=0.70 infra/vast.sh rent trainer2 flash-3
# to each machine: flash-3's rollouts, flash-1's train shards under names that do not collide, flash-1's eval and transfer
rsync -a runs/flash-3/teacher/rollouts/ root@<trainer>:/workspace/run/rollouts/
for f in runs/flash-1/teacher/rollouts/train/*.parquet; do
  rsync "$f" "root@<trainer>:/workspace/run/rollouts/train/flash1-$(basename "$f")"; done
rsync -a runs/flash-1/teacher/rollouts/eval runs/flash-1/teacher/rollouts/transfer root@<trainer>:/workspace/run/rollouts-old/
# a pull leaves out the checkpoints arm 1 keeps only until they are replayed
EXCLUDE='ckpt-*' nohup caffeinate -i infra/sync_pull.sh flash-3 > runs/flash-3/sync.log 2>&1 &
EXCLUDE='ckpt-*' STOP_AT=<t> HARD_AT=<t> nohup caffeinate -i infra/release.sh flash-3 trainer > runs/flash-3/release-trainer.log 2>&1 &
EXCLUDE='ckpt-*' STOP_AT=<t> HARD_AT=<t> nohup caffeinate -i infra/release.sh flash-3 trainer2 > runs/flash-3/release-trainer2.log 2>&1 &
# three minutes before the arms: loss positions a second and peak memory, a batch as three forwards and as one
infra/vast.sh ssh flash-3 trainer 'cd /workspace/draft && TRITON_F32_DEFAULT=ieee .venv/bin/python - \
  configs/train.flash3.yaml /workspace/run/rollouts' < reports/flash-3/step_timing.py
infra/vast.sh ssh flash-3 trainer 'ARMS=a1-lk,a7-old6,a3-lk-lr1e-6,a5-tvdce BASELINES=1 \
  nohup bash /workspace/draft/infra/pilot.sh trainer > /workspace/run/pilot.log 2>&1 < /dev/null &'
infra/vast.sh ssh flash-3 trainer2 'ARMS=a8-all24,a2-mix,a6-nothink,a4-lk-lr4e-6 \
  nohup bash /workspace/draft/infra/pilot.sh trainer2 > /workspace/run/pilot.log 2>&1 < /dev/null &'
```

With `ARMS`, `infra/pilot.sh` checks the gate gradients under both of Triton's float modes, replays the stock 0.8B and
the stock 2B over every held-out set (`BASELINES=1`), then for each arm trains it (`draftkit train
configs/train.flash3.yaml --arms <arm>`) and replays its last and its averaged weights over the old and the new
held-out sets, at every draft temperature of rule C; arm 1's kept checkpoints are replayed the same way and deleted.

At home, for the weights that would ship (and any arm worth reading as a file): the export the mesh would load,
and its replay on llama.cpp:

```sh
export LLAMA_CPP=/Volumes/PortableSSD/draft-runs/llama.cpp   # the pinned tag, built with llama-imatrix
uv run draftkit export --checkpoint runs/flash-3/trainer/train/<arm>/final-ema --out runs/flash-3/local/export/<arm> \
  --llama-cpp $LLAMA_CPP --rollouts runs/flash-1/teacher/rollouts --calib runs/flash-3/teacher/rollouts
uv run draftkit replay --draft runs/flash-3/local/export/<arm>/draft-Q4_K_M.gguf --rollouts runs/flash-3/teacher/rollouts \
  --split test --profiles configs/prompts.flash3.yaml --out runs/flash-3/local/replay/<arm>-Q4_K_M-mix-test
```

The report is `reports/flash-3/report.md`, from the `analysis.py` beside this plan, as flash-2's is.

## 12. How each number was made

- **The temperature sweep of section 1.4**: [`draft_temperature.py`](draft_temperature.py) (`uv run python
  reports/flash-3/draft_temperature.py`, about 12 minutes a draft on this Mac the first time; it keeps each draft's
  top 20 per position in `runs/flash-3/local/`). It writes [`draft_temperature.json`](draft_temperature.json) and
  checks that a draft temperature of 0 reproduces rule A. Its figures at the target's temperature are replay's to
  within 0.001; it ran on this Mac in float32, the trainer's replays on a GPU.
- **Sections 1.2, 1.3 and the rest of 1.4**: [`evidence.py`](evidence.py), from the repository root (`uv run python
  reports/flash-3/evidence.py`). It reads `runs/flash-2/trainer` (each replay's `tau.csv`, three configurations'
  `metrics.jsonl`, the train rollouts), writes [`evidence.json`](evidence.json) and changes nothing under `runs/`.
  It checks itself against the gate's figure of flash-2's report (+1.85%).
- **A source's tokens at each size** are those of its rollouts among the first 500, 1,000, 2,000 and 4,000 train
  rollouts in the trainer's order, which is how flash-2 cut its data.
- **Train tokens seen** at a step are the step times 4,483 loss positions.
- **Section 1.1 and every figure with an interval** are flash-2's report's.
- **The projections of section 7**: today's gain plus a slope times a number of doublings. The slopes are flash-2's
  two, 0.23 (a line through its four sizes) and 0.32 (the mean of its last two doublings). The low end counts only
  the doublings of the old sources' own tokens (2.14M to 5.1M at 10M new tokens: 1.3), the high end those of all
  tokens (2.14M to 22M: 3.4). New sources run from the unseen source's gain today to that of a trained-on source
  with as many tokens of its own, plus the same doublings. Thinking text is held between flat, which is what its
  last doubling showed, and 0.4 points a doubling.
- **Recording**: flash-1's 150 tokens a second over its recording, and its 2.5 ms of loop work per slot and token
  from its server logs. The recorder's other figures were measured on this Mac (an M1 Pro) with the pinned 0.8B
  Q4_K_M, which has the target's vocabulary, through the kit's own `Teacher.many`; the estimate for flash-1's
  machine is arithmetic on those. The price and the three times are from the rent event in
  `runs/flash-3/manifest/offers.jsonl`.
- **The manifest's counts**: [`manifest.json`](manifest.json), written when the manifest was built.
- **Section 5.5 and the files of section 6**: [`analysis.py`](analysis.py) (`uv run python
  reports/flash-3/analysis.py`), from the replays under `runs/flash-3/local/replay`, into [`data.json`](data.json).
  The float32 replays ran in PyTorch on this Mac; the files ran on llama.cpp at the pinned tag through
  `infra/gguf_topk.cpp` (`LLAMA_CPP=/Volumes/PortableSSD/draft-runs/llama.cpp uv run draftkit replay --draft
  <file>.gguf …`). The importance matrix is `llama-imatrix --parse-special -c 512` over 401 train rollouts of all 24
  kinds, 400,708 tokens, rendered with their special tokens. The mix of precisions was read off today's file with
  gguf-py and is `infra/q4-mesh.types`. The average of two runs is of their top 20 logits per
  position, kept by `draft_temperature.py`.
- **The padding of section 5.4**: counted over 11,250 new and flash-1's 4,000 train rollouts as
  `draftkit.train.micro_batches` batches them.

## Sources

The literature behind sections 2 and 5 is the review's, in `research_notes/Draft model training review/`:
[NVIDIA Model Optimizer, 17 November 2026](https://nvidia.github.io/Model-Optimizer/announcements/20261117-qwen38-27b-external-drafts-lpx.html) ·
[LK losses](https://arxiv.org/abs/2602.23881) · [Xia et al.](https://arxiv.org/abs/2609.24150) ·
[TVP](https://arxiv.org/abs/2611.00588) · [AdaSPEC](https://arxiv.org/abs/2510.19779) ·
[Hong et al.](https://arxiv.org/abs/2503.07807) · [Wortsman et al.](https://arxiv.org/abs/2109.01903).
Read for this plan on 2026-12-03: NVIDIA's [loss](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/speculative/plugins/hf_external.py),
[recipe](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt_recipes/general/speculative_decoding/external_draft.yaml) and
[guide](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/speculative_decoding/doc/external_draft.md) ·
[draft temperature, 2611.33111](https://arxiv.org/abs/2611.33111) · [vLLM PR 67770](https://github.com/vllm-project/vllm/pull/67770) ·
[REAL, 2611.14399](https://arxiv.org/abs/2611.14399) · [LEGOSpec, 2611.33004](https://arxiv.org/abs/2611.33004) ·
[DFlash2 fine-tune for Qwen3.8-27B](https://huggingface.co/shanjiaz/Qwen3.8-27B-speculator.dflash2-agentic-medium) ·
[incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) ·
[long context, 2612.03576](https://arxiv.org/abs/2612.03576) · [tuning MTP heads, 2611.34092](https://arxiv.org/abs/2611.34092) ·
[rate against run length, 2409.19913](https://arxiv.org/abs/2409.19913) ·
[FLA 1802](https://github.com/fla-org/flash-linear-attention/issues/1802), [FLA 1760](https://github.com/fla-org/flash-linear-attention/issues/1760) ·
[transformers 47773](https://github.com/huggingface/transformers/pull/47773). These were read by an agent through page
readers; spot-check a number before quoting it outside.
