# Stock, draft-1, draft-2 and draft-3 compared

Written 2026-12-05. It sets the stock draft and the three trained drafts side by side, on the measures of the third
pilot's page ([Flash-3 Pilot Outcome](https://claude.ai/artifact/VEiMuNez6jmVwEnXKzLhD6)). The names are mine: a
draft is the checkpoint its pilot kept.

| | what it is |
|---|---|
| stock | Qwen3.5-0.8B as published. The mesh loads bartowski's Q4_K_M of it today |
| draft-1 | flash-1's chosen checkpoint, `mix-lr1e-05/ckpt-000120` ([report](../flash-1/report.md)) |
| draft-2 | flash-2's `lk-served/ckpt-000950`, the one its report kept and flash-3 carried on ([report](../flash-2/report.md)) |
| draft-3 | flash-3's final draft: arm 1, `a1-lk`, its averaged weights ([report](../flash-3/report.md)) |

Nothing was replayed for this. The SSD that holds the runs was not connected, so every figure is one the three
pilots' analyses had already worked out, read from their files by [`compare.py`](compare.py) (section 11). That
leaves gaps, which section 10 lists. The same figures are on the page
[Flash Drafts Compared](https://claude.ai/artifact/FdAD7h95EdZ2TmB1xZyziH).

A gain is tokens per pass at 4 drafted tokens over the stock draft on the same rollouts: the mean of greedy text
under rule G and the mesh's default sampler under rule A. Brackets are 95% intervals from resampling rollouts.

## The short version

**Each draft is ahead of the one before it on every set they share, and none comes near the gate.** On flash-1's
transfer set, the one set all three were replayed on, draft-1 yields 0.44% more tokens per pass than the stock draft
(0.07 to 0.79), draft-2 1.29% (0.97 to 1.63) and draft-3 1.99% (1.65 to 2.31). G3 (a) wants 5% there and 10% on
flash-1's eval, where the three have 1.42%, 1.84% and 2.63% (the first two on all of it, the third on the half
that chose no checkpoint).

1. **Draft-2 over draft-1 is the recipe, and it was worth half a point.** On the same 2.14M tokens: +0.42% on
   flash-1's eval (0.30 to 0.53) and +0.81% on its transfer set (0.56 to 1.06). Thinking text did not move: +0.20%
   (0.00 to 0.40).
2. **Draft-3 over draft-2 is the text, and it was worth 0.6 to 1.5 points.** Ten times the tokens over four times
   the kinds: +0.60% on flash-1's eval (0.41 to 0.80) and +0.68% on its transfer set (0.40 to 0.95), +1.17% on the
   new test set (0.98 to 1.36) and +1.48% on the new eval (1.23 to 1.76). Thinking text gains 1.3 to 2.8 points more.
3. **Draft-3's lead is in the kinds of text draft-2 never saw.** Rewriting +9.5%, answers under a format constraint
   +4.9%, SQL +4.7%, summaries of bills +4.5%, tool calls +3.1%. It is ahead on 17 of the 18 new kinds. On the six
   kinds both trained on it leads by a point at most.
4. **Thinking text holds most of every draft's gain.** Under rule A on flash-1's eval: +5.86%, +6.05% and +7.48%.
   On its transfer set: +6.85%, +7.30% and +9.26%.
5. **As the file the mesh would load, the order holds.** Exported the way today's file was made, on the new test
   set: the stock draft is 0.24% above today's file, draft-2 1.36% and draft-3 2.54%. As Q8_0 files: 1.22%, 2.34%
   and 3.57%. Draft-1 was never exported.
6. **Rule C adds to each draft.** On the new test set's default sampler, against today's mesh: the rule alone
   +3.41%, with draft-2 +4.54%, with draft-3 +5.74%. On thinking text: +3.41%, +10.72% and +13.89%.
7. **Every draft passes G3 (b), and they differ by a few hundredths.** As 4-bit files on the new test set, on
   flash-1's ring times: today's file projects to 1.91× the no-draft speed, draft-2 to 1.93× and draft-3 to 1.96×.

**What it says.** Draft-3 is the draft to keep: it is ahead of draft-2 on all five sets with every interval clear of
zero, and draft-2 is ahead of draft-1 on both sets they share. That is the flash-3 report's own conclusion, and
nothing in the two earlier drafts argues against it. The three runs cost $19.06, $7.32 and $50.49 of rented time.

## 1. The four drafts

| | stock | draft-1 | draft-2 | draft-3 |
|---|---|---|---|---|
| run | | flash-1, 26 and 27 November | flash-2, 29 and 30 November | flash-3, 3 and 4 December |
| checkpoint | Qwen3.5-0.8B as published | `mix-lr1e-05/ckpt-000120` | `lk-served/ckpt-000950` | `a1-lk`, averaged weights at the last step |
| train tokens | | 2,139,524 | the same 2,139,524 | 22,205,457: flash-1's and 20.07M new |
| kinds of text | | 6 | 6 | 24 |
| thinking text, share of tokens | | 25% | 25% | 39% |
| loss | | `mix`: half KL, half total variation | `lk-served`: on the distribution the mesh draws from | `lk-served` |
| rate | | 1e-5 | 2e-6 | 2e-6 |
| loss positions a step | | about 35,600 | about 4,500 | about 4,400 |
| steps | | 120 of 180: two of three passes | 950 of 952: two passes | 5,033: one pass |
| warm-up | | 22 steps | 100 steps | 100 steps |
| embedding table | | trained | frozen | frozen |
| weights kept as | | bf16 | float32 | float32, a running average |
| chosen on | | 300 eval rollouts, best of 6 checkpoints | 800 eval rollouts under rule C, best of 11 | the best of arms 1 to 5 on the selection rollouts; its last step, no checkpoint chosen |
| run, rented time | | $19.06 | $7.32 | $50.49 |

- **Draft-2 is not the checkpoint flash-2's sweep chose.** The sweep chose `mix-lr2e-06/ckpt-000475`, and its gate
  figures (+1.85% on eval, +0.95% on transfer) are that checkpoint's. The report kept `lk-served/ckpt-000950` as the
  one to keep, level on eval and 0.34% better on transfer, and flash-3 replayed and exported that one. On the new
  sets the two are close: the sweep's choice has +1.08% on test, +0.88% on the new eval and +0.55% on the new
  transfer set, where draft-2 has +1.11%, +1.01% and +0.27%.
- **A run's rented time is the whole pilot.** Flash-1 paid for a teacher ($15.91), a ring ($1.01) and a trainer
  ($2.13). Flash-2 recorded nothing: one trainer for 14 configurations, $4.16 of work and $3.16 of idle time.
  Flash-3 paid for a teacher ($42.35) and two trainers for eight arms ($8.14).

## 2. Over the stock draft, set by set

| set | rollouts | stock | draft-1 | draft-2 | draft-3 |
|---|---|---|---|---|---|
| flash-1's transfer set | 400 | 2.674 | +0.44% [0.07, 0.79] | +1.29% [0.97, 1.63] | **+1.99%** [1.65, 2.31] |
| flash-1's eval, all of it | 1,198 | 2.717 | +1.42% [1.26, 1.59] | +1.84% [1.68, 1.99] | not read |
| flash-1's eval, checking half | 398 | 2.691 | not read | +2.01% [1.73, 2.29] | **+2.63%** [2.36, 2.90] |
| new test set, 24 kinds | 640 | 2.780 | not replayed | +1.11% [0.92, 1.31] | **+2.30%** [2.07, 2.53] |
| new eval, checking half, the 18 new kinds | 472 | 2.825 | not replayed | +1.01% [0.79, 1.23] | **+2.51%** [2.25, 2.78] |
| new transfer set, questions about a table | 300 | 3.942 | not replayed | +0.27% [−0.17, 0.72] | **+0.95%** [0.54, 1.34] |

- **A row holds drafts on the same rollouts.** Draft-1 was replayed on flash-1's sets and nowhere else. On its eval
  it was read over all 1,198 rollouts; flash-3 read draft-3 on the 398 that chose no checkpoint. Draft-2 is on
  both, and it reads 0.17 points higher on the 398 than on all of them. So 1.42% and 2.63% are not on the same
  rollouts, and the distance between draft-1 and draft-3 on that eval is the two steps of section 3: about a point.
- **Flash-1's transfer set is the clean row.** CNN/DailyMail summaries, a kind no draft trained on, 400 rollouts
  that chose nothing for anyone. Each step is about 0.7 to 0.8 points.
- **On tables every draft is near the stock draft**, which already yields 3.94 tokens per pass there. Draft-2's
  interval includes zero.

On flash-1's transfer set by sampler profile, each row on the same rollouts for all three:

| | rollouts | stock | draft-1 | draft-2 | draft-3 |
|---|---|---|---|---|---|
| greedy text, rule G | 200 | 2.752 | +0.31% [−0.22, 0.85] | +1.31% [0.82, 1.81] | +2.12% [1.64, 2.63] |
| default sampler, rule A | 200 | 2.597 | +0.57% [0.12, 1.04] | +1.27% [0.79, 1.72] | +1.84% [1.37, 2.28] |
| card sampler, rule A | 74 | 2.685 | +0.56% [−0.46, 1.56] | +1.63% [0.76, 2.49] | +2.45% [1.54, 3.37] |
| thinking text, rule A | 70 | 2.531 | +6.85% [5.80, 7.90] | +7.30% [6.29, 8.43] | +9.26% [8.04, 10.72] |

On flash-1's eval the card-sampler rollouts chose no checkpoint for any draft, so all three share them: +1.17%
[0.75, 1.60], +1.62% [1.32, 1.96] and +2.19% [1.82, 2.56] on 226 rollouts. The page's measure selector has greedy
text, the default sampler and the card sampler on every set.

## 3. What each step added

One draft over the one before it, both on the same rollouts:

| step | read on | rollouts | rules G and A | thinking text, rule A |
|---|---|---|---|---|
| draft-1 over stock | flash-1's transfer set | 400 | +0.44% [0.07, 0.79] | +6.85% [5.80, 7.90] |
| | flash-1's eval, all of it | 1,198 | +1.42% [1.26, 1.59] | +5.86% [5.29, 6.45] |
| draft-2 over draft-1 | flash-1's transfer set | 400 | +0.81% [0.56, 1.06] | |
| | flash-1's eval, all of it | 1,198 | +0.42% [0.30, 0.53] | +0.20% [0.00, 0.40] |
| draft-3 over draft-2 | flash-1's transfer set | 400 | +0.68% [0.40, 0.95] | +1.83% [1.25, 2.42] |
| | flash-1's eval, checking half | 398 | +0.60% [0.41, 0.80] | +1.34% [1.11, 1.57] |
| | new test set | 640 | +1.17% [0.98, 1.36] | +2.31% [1.91, 2.78] |
| | new eval, checking half | 472 | +1.48% [1.23, 1.76] | +2.78% [2.29, 3.34] |
| | new transfer set | 300 | +0.68% [0.29, 1.02] | +1.48% [0.88, 2.03] |

- **Draft-1 to draft-2 changed the recipe and kept the text.** Steps an eighth the size at a fifth of the rate, five
  times as many of them, a longer warm-up, the embedding table frozen, float32 checkpoints, and a loss on the
  distribution the mesh draws from. Under rules G and A that bought 0.4 points on eval and 0.8 on transfer. Under
  rule C, with the draft drawn at the target's temperature, it bought more: +0.94% on eval (0.84 to 1.03) and +1.57%
  on transfer (1.36 to 1.78).
- **Draft-2 to draft-3 changed the text and kept the recipe.** 22.2M tokens in place of 2.14M, 24 kinds in place of
  six, one pass in place of two, inputs of up to 4,096 tokens, and the weights averaged. On flash-1's sets, whose
  kinds draft-2 already had, that is 0.6 to 0.7 points for 3.4 doublings of the text. On the new sets, which hold
  kinds draft-2 never saw, it is 1.2 to 1.5.
- **The first step is the largest and the cheapest to read wrong.** Draft-1's 1.42% on eval includes the 300
  rollouts that chose its checkpoint; on the 898 that chose nothing flash-1's README has 1.40%.
- **Thinking text moved with the text and not with the recipe**: +0.2 points from draft-1 to draft-2, +1.3 to +2.8
  from draft-2 to draft-3, whose recording has 8.1M tokens of it where flash-1's has 0.5M.

## 4. Thinking text

Under rule A, which the primary score does not read:

| set | rollouts | stock | draft-1 | draft-2 | draft-3 |
|---|---|---|---|---|---|
| flash-1's transfer set | 70 | 2.531 | +6.85% [5.80, 7.90] | +7.30% [6.29, 8.43] | +9.26% [8.04, 10.72] |
| flash-1's eval | 230 | 2.445 | +5.86% [5.29, 6.45] | +6.05% [5.51, 6.59] | +7.48% [6.87, 8.09] |
| new test set | 136 | 2.425 | not replayed | +5.48% [4.82, 6.21] | +7.92% [7.04, 8.84] |
| new eval, checking half | 95 | 2.374 | not replayed | +5.43% [4.63, 6.30] | +8.35% [7.40, 9.46] |
| new transfer set | 46 | 3.090 | not replayed | +8.05% [6.72, 9.61] | +9.65% [8.22, 11.37] |

No checkpoint was chosen on thinking rollouts, so on flash-1's eval all three drafts share the 230. Every draft
gains three to four times as much here as on ordinary text. Draft-1 and draft-2 are level, inside each other's
intervals; draft-3 is 1.3 to 2.8 points above draft-2.

## 5. By kind of text

Draft-2 and draft-3 over the stock draft on the new test set and the checking half of the new eval together, 1,112
rollouts, where draft-2 has +1.07% [0.92, 1.21] and draft-3 +2.39% [2.21, 2.56]. Draft-1 was never replayed here.

| kind | rollouts | stock | draft-2 | draft-3 | draft-3 over draft-2 |
|---|---|---|---|---|---|
| `smol_rewrite` | 32 | 2.71 | +0.45% | +10.15% | **+9.52%** [6.84, 12.62] |
| `smol_constraints` | 32 | 2.21 | −0.08% | +4.77% | **+4.92%** [2.60, 6.84] |
| `text_to_sql` | 36 | 3.46 | +1.58% | +6.30% | **+4.65%** [2.87, 6.12] |
| `billsum` | 30 | 2.69 | +1.32% | +5.86% | **+4.46%** [3.49, 5.51] |
| `nemotron_tool` | 60 | 3.53 | +1.91% | +5.11% | **+3.13%** [1.51, 4.79] |
| `wildchat_en` | 76 | 2.54 | +0.89% | +3.53% | **+2.63%** [1.70, 3.85] |
| `systemchats` | 50 | 2.43 | +0.67% | +3.02% | **+2.40%** [1.59, 3.27] |
| `nemotron_stem` | 70 | 3.28 | −0.03% | +1.75% | **+1.79%** [1.33, 2.23] |
| `agentinstruct_logic` | 36 | 3.16 | +1.56% | +3.10% | **+1.53%** [1.03, 2.02] |
| `wildchat_east` | 74 | 2.37 | +0.65% | +2.14% | **+1.46%** [0.95, 1.94] |
| `rag12000` | 34 | 3.37 | +0.40% | +1.72% | +1.31% [−0.01, 2.39] |
| `agentinstruct_rc` | 36 | 2.81 | +0.80% | +2.10% | **+1.26%** [0.79, 1.77] |
| `agentinstruct_code` | 54 | 3.64 | +1.01% | +2.10% | **+1.08%** [0.68, 1.49] |
| `wildchat_mid` | 68 | 2.34 | +1.24% | +2.21% | **+0.95%** [0.52, 1.47] |
| `wildchat_west` | 82 | 2.48 | +1.41% | +2.31% | **+0.88%** [0.51, 1.27] |
| `agentinstruct_creative` | 52 | 2.57 | +1.04% | +1.66% | **+0.61%** [0.25, 1.02] |
| `numinamath` | 66 | 3.73 | +0.50% | +1.01% | **+0.50%** [0.14, 0.89] |
| `agentinstruct_edit` | 32 | 3.24 | +1.38% | +1.27% | −0.11% [−0.95, 0.61] |
| `ultrachat` (both) | 44 | 2.43 | +1.45% | +2.55% | **+1.06%** [0.43, 1.85] |
| `aya` (both) | 20 | 2.39 | +1.40% | +2.14% | +0.70% [−0.06, 1.68] |
| `gsm8k` (both) | 32 | 4.00 | +3.01% | +3.71% | +0.68% [−0.23, 1.79] |
| `magicoder` (both) | 44 | 3.63 | +2.13% | +2.27% | +0.14% [−0.47, 0.78] |
| `dolly` (both) | 20 | 2.61 | +2.36% | +2.42% | +0.06% [−0.57, 0.77] |
| `oasst2` (both) | 32 | 2.46 | +1.88% | +1.63% | −0.22% [−1.04, 0.56] |

A lead whose interval excludes zero is in bold; "both" marks the six kinds both drafts trained on. A kind has 20
to 82 rollouts, so its own interval is wide.

- **Sixteen of the eighteen new kinds have draft-3 clearly ahead**, one more is ahead with an interval that touches
  zero, and editing a supplied text is level.
- **On the six kinds both trained on, draft-3 leads by a point at most**, and only on synthetic chat is the lead
  outside its interval. Ten times the text gave these kinds 3.7 times as much of their own, 7.93M tokens for 2.14M.
- **The kinds where draft-2 gains nothing are among those draft-3 gains on.** Rewriting, format constraints and
  science questions are within half a point of the stock draft for draft-2; draft-3 has +10.15%, +4.77% and +1.75%.

## 6. As the file the mesh would load

Each file through llama.cpp at the mesh's pinned tag, over the file the mesh loads today, bartowski's Q4_K_M of the
stock draft (580 MB). The last two columns are over the stock draft's file of the same kind:

| file | MB | set | stock | draft-2 | draft-3 | draft-2, like for like | draft-3, like for like |
|---|---|---|---|---|---|---|---|
| Q4_K_M, the kit's export | 568 | new test set | +0.24% [0.12, 0.36] | +1.36% [1.14, 1.58] | **+2.54%** [2.31, 2.78] | +1.11% | +2.29% |
| | | flash-1's eval, checking half | +0.23% [0.03, 0.41] | +2.12% [1.80, 2.42] | **+2.72%** [2.38, 3.05] | +1.89% | +2.48% |
| | | flash-1's transfer set | +0.14% [−0.08, 0.38] | +1.66% [1.32, 2.01] | **+2.45%** [2.10, 2.79] | +1.52% | +2.31% |
| Q8_0 | 812 | new test set | +1.22% [1.05, 1.38] | +2.34% [2.13, 2.55] | +3.57% [3.33, 3.81] | +1.11% | +2.33% |
| | | flash-1's eval, checking half | +1.23% [1.00, 1.47] | +3.35% [3.01, 3.68] | +3.93% [3.57, 4.27] | +2.09% | +2.67% |
| | | flash-1's transfer set | +1.14% [0.87, 1.42] | +2.47% [2.13, 2.83] | +3.11% [2.74, 3.48] | +1.31% | +1.94% |
| float32 weights, in PyTorch | | new test set | +1.23% [1.06, 1.39] | +2.35% [2.14, 2.57] | +3.54% [3.31, 3.79] | +1.11% | +2.29% |
| | | flash-1's eval, checking half | +1.28% [1.05, 1.51] | +3.32% [2.98, 3.65] | +3.94% [3.60, 4.26] | +2.01% | +2.62% |
| | | flash-1's transfer set | +1.11% [0.83, 1.40] | +2.42% [2.07, 2.80] | +3.12% [2.75, 3.49] | +1.29% | +1.99% |

- **Every draft keeps its gain as a file.** Like for like, draft-2 has 1.11% over the stock draft's 4-bit file on
  test where its float32 weights have 1.11%, and draft-3 has 2.29% where its weights have 2.29%.
- **These figures read higher than section 2's** because today's 4-bit file is 1.2% under the stock draft's own
  weights, and every row here is over that file.
- **Four bits cost each draft about a point**, and eight bits cost nothing: the Q8_0 rows are the float32 rows.
- **On thinking text**, draft-3's 4-bit export is 7.72% above today's file on test and draft-2's 5.57%.
- **Draft-1 was never exported.** Flash-1 measured no file of its own draft.

## 7. Rule C

Rule C lets the draft be drawn at a temperature of its own, and needs a new Pick in the mesh. Flash-3's replays hold
each draft at 0.3 to 0.8 of the rollout's temperature; the best is chosen on selection rollouts and read on the
others. Against today's mesh, which is the stock draft under rule A:

| set | text | the rule alone, stock draft | draft-2 alone, rule A | draft-3 alone, rule A | draft-2 and the rule | draft-3 and the rule |
|---|---|---|---|---|---|---|
| new test set | default sampler | +3.41% | +1.03% | +2.00% | +4.54% | **+5.74%** |
| | thinking text | +3.41% | +5.48% | +7.92% | +10.72% | **+13.89%** |
| new eval, checking half | default sampler | +3.54% | +1.05% | +2.37% | +4.50% | +6.16% |
| | thinking text | +3.59% | +5.43% | +8.35% | +10.83% | +14.76% |
| new transfer set | default sampler | +2.42% | +0.76% | +1.26% | +2.68% | +3.54% |
| | thinking text | +2.31% | +8.05% | +9.65% | +13.15% | +15.48% |
| flash-1's eval, checking half | default sampler | +2.75% | +1.78% | +2.29% | +4.60% | +5.25% |
| | thinking text | +3.13% | +6.05% | +7.48% | | +12.66% |
| flash-1's transfer set | default sampler | +3.11% | +1.27% | +1.84% | +4.79% | +5.33% |
| | thinking text | +2.82% | +7.30% | +9.26% | | +13.11% |

The best temperatures: the stock draft at 0.5 on the new sets and 0.4 on flash-1's; draft-2 at 0.6, and 0.7 on
thinking text; draft-3 at 0.6 on the new sets, 0.5 on flash-1's and 0.7 on thinking text. Draft-2's replay of
flash-1's thinking text has no temperature of its own, so those two cells are empty.

Draft-1 was only ever replayed with the draft drawn at the target's temperature, as flash-1 and flash-2 read rule
C. Read that way on all of flash-1's eval, against the stock draft under rule A:

| text | rollouts | the rule alone, stock draft | draft-1 and the rule | draft-2 and the rule |
|---|---|---|---|---|
| default sampler | 599 | −2.99% | +0.52% | +2.03% |
| thinking text | 230 | −1.54% | +7.64% | +8.81% |

- **The rule and the draft add, for both drafts that have the reading.** On the new test set's default sampler the
  rule is worth 3.4% alone and each draft keeps what it has under rule A on top of it.
- **At the target's temperature the rule costs the stock draft 3%**, draft-1 makes that up and draft-2 turns it into
  a gain. The draft's own temperature is what makes the rule pay with any draft, the stock one included.

## 8. Speed on the ring

No draft has run on a ring. These are flash-1's ring times, a pass of 112.6 ms and a draft step of 4.38 ms, with
each draft's tokens per pass at 4 drafted tokens: the mean of greedy text under rule G and the default sampler under
rule A. Without a draft the ring wrote 10.57 tokens a second.

| draft | as | read on | against no draft | tokens a second |
|---|---|---|---|---|
| stock | float weights | flash-1's eval, all of it | 1.887× | 19.94 |
| draft-1 | float weights | flash-1's eval, all of it | 1.914× | 20.23 |
| draft-2 | float weights | flash-1's eval, all of it | 1.922× | 20.30 |
| stock | today's file | flash-1's eval, all of it | 1.864× | 19.70 |
| stock | Q4_K_M, the kit's export | flash-1's eval, all of it | 1.867× | 19.73 |
| draft-2 | Q4_K_M, the kit's export | flash-1's eval, all of it | 1.902× | 20.11 |
| draft-3 | Q4_K_M, the kit's export | flash-1's eval, all of it | 1.913× | 20.21 |
| draft-3 | Q8_0, if its step costs what a 4-bit step does | flash-1's eval, all of it | 1.933× | 20.42 |
| stock | today's file | new test set | 1.908× | 20.16 |
| stock | Q4_K_M, the kit's export | new test set | 1.912× | 20.20 |
| draft-2 | Q4_K_M, the kit's export | new test set | 1.933× | 20.42 |
| **draft-3** | **Q4_K_M, the kit's export** | **new test set** | **1.956×** | **20.67** |
| draft-3 | Q8_0, if its step costs what a 4-bit step does | new test set | 1.976× | 20.88 |

The float-weight rows are as flash-1 and flash-2 projected their own drafts, and the file rows are flash-3's
replays through llama.cpp, so the two blocks are not on one footing: a 4-bit file is a point under its weights.
Draft-1 has no file and draft-3 no projection as float weights. G3 (b) asks for 1.2× and every row passes it. From
today's file to draft-3's is 2.5% of speed.

## 9. The gate and the cost

| | flash-1's eval | read on | flash-1's transfer set | G3 (a): +10% and +5% | run, rented time |
|---|---|---|---|---|---|
| draft-1 | +1.42% | all 1,198 rollouts | +0.44% | fails | $19.06 |
| draft-2 | +1.84% | all 1,198 rollouts | +1.29% | fails | $7.32 |
| draft-3 | +2.63% | the 398 that chose nothing | +1.99% | fails | $50.49 |

The three pilots cost $76.87 of rented time together. The gate is as far off as it was: flash-3's report puts the
slope at 0.3 points a doubling of the text, so +10% is out of reach of any amount this project would record.

## 10. Not measured

- **Draft-1 on the new test, eval and transfer sets.** Its weights were replayed on flash-1's sets only. One
  float32 replay of `runs/flash-1`'s checkpoint over flash-3's held-out rollouts would fill the first column of
  sections 2, 4 and 5.
- **Draft-1 as a file.** It was never exported, so sections 6 and 8 have no file of it. One `draftkit export` and
  a replay through llama.cpp.
- **The three drafts on one reading of flash-1's eval.** Draft-1 is on all of it and draft-3 on the checking half.
  Both replays exist under `runs/`, so this is a reading of files and no new replay.
- **Draft-3 against draft-1 directly.** The same: both replays exist for flash-1's sets.
- **Any draft in a consumer of the mesh, or on a ring.** As in the flash-3 report's section 11.

All but the last need the SSD connected and nothing rented.

## 11. How each number was made

[`compare.py`](compare.py) reads the three pilots' analysis outputs and writes the page's seven datasets to
`page/data/`, each with the script as its note of origin, and prints the tables above:

```sh
uv run python reports/comparison/compare.py
```

| figures | from |
|---|---|
| draft-1 over stock; draft-2 over draft-1; draft-2 on all of flash-1's eval | [`reports/flash-2/data.json`](../flash-2/data.json): `flash1` (flash-1's own replays), `versus`, `primary`, `gains` |
| draft-3 over stock; draft-2 on the new sets and on the checking half of flash-1's; draft-3 over draft-2; by kind | [`reports/flash-3/data.json`](../flash-3/data.json): `arms.a1-lk.ema`, `baselines.lk-served`, `gguf.old.*.float32.tuned_vs_stock`, `pairs.flash2` |
| the files and their speed | flash-3's page datasets, [`files.json`](../flash-3/page/data/files.json) and [`ring.json`](../flash-3/page/data/ring.json) |
| speed as float weights | `projection.best` of flash-2's file; for draft-1, the "Level 3" table of [`reports/flash-1/report.md`](../flash-1/report.md) |
| cost | flash-1's report, flash-2's `machines`, flash-3's [`machines.json`](../flash-3/page/data/machines.json) |

- **Draft-2 has two readings on flash-1's sets**, flash-2's own replay on its trainer and flash-3's on this Mac.
  A row uses the one made beside the other drafts of the row. On the transfer set they are +1.295% and +1.294%.
- **The stock draft was replayed in each run.** The script refuses a row whose drafts do not share their number of
  rollouts or whose stock replays differ by more than 0.1%; they differ by 0.04% at most.
- **Figures from flash-2's file are kept to four places**, since that file holds them unrounded and a figure
  rounded twice can print a hundredth off its own report.
- **Rule C at the target's temperature** is each draft's tokens per pass under rule C over the stock draft's under
  rule A, on the same replay's rows.

The page is a Dashboard-type artifact. Its source is [`page/index.html`](page/index.html), and
[`page/assets.json`](page/assets.json) maps each dataset to its uploaded file.
