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

Most figures are the three pilots' own. What no pilot had read was read for this on 5 December: flash-1's eval one
way for all three drafts, draft-3 against draft-1 on the same rollouts, and draft-1 on flash-3's sets and as files,
for which its weights were replayed and exported on this Mac (section 10). Nothing was rented. The same figures are
on the page [Flash Drafts Compared](https://claude.ai/artifact/FdAD7h95EdZ2TmB1xZyziH).

A gain is tokens per pass at 4 drafted tokens over the stock draft on the same rollouts: the mean of greedy text
under rule G and the mesh's default sampler under rule A. Brackets are 95% intervals from resampling rollouts.

## The short version

**Each draft is ahead of the one before it on every set but one, and none comes near the gate.** On the new test
set, 24 kinds of text, draft-1 yields 0.51% more tokens per pass than the stock draft (0.28 to 0.72), draft-2 1.11%
(0.92 to 1.31) and draft-3 2.30% (2.07 to 2.53). On flash-1's transfer set they yield 0.44%, 1.29% and 1.99%. G3 (a)
wants 5% there and 10% on flash-1's eval, where the three have 1.42%, 1.84% and 2.44%. The one set is the new
transfer set, questions about a table, where draft-1 and draft-2 are level with each other and with the stock draft.

1. **Draft-1 does not carry far from the six kinds it trained on.** On the checking half of flash-1's eval, which
   is those six, it has +1.58%. On the checking half of the new eval, which is the eighteen new kinds, it has
   +0.38% (0.16 to 0.59): a quarter of its gain. Draft-2 keeps half of its own there, +1.01% of +2.01%, and
   draft-3, which trained on them, nearly all, +2.51% of +2.63%.
2. **Draft-2 over draft-1 is the recipe, and it was worth 0.4 to 0.8 points.** On the same 2.14M tokens: +0.42% on
   flash-1's eval (0.30 to 0.53), +0.81% on its transfer set (0.56 to 1.06), +0.60% on the new test set (0.46 to
   0.73) and +0.63% on the new eval (0.48 to 0.78). Thinking text did not move on any set.
3. **Draft-3 over draft-2 is the text, and it was worth 0.6 to 1.5 points.** Ten times the tokens over four times
   the kinds: +0.59% on flash-1's eval (0.48 to 0.71), +0.68% on its transfer set (0.40 to 0.95), +1.17% on the
   new test set (0.98 to 1.36) and +1.48% on the new eval (1.23 to 1.76). Thinking text gains 1.3 to 2.8 points more.
4. **Draft-3 over draft-1, read directly, is one to two points.** +1.77% on the new test set (1.56 to 1.99), +2.12%
   on the new eval (1.87 to 2.40), +1.01% on flash-1's eval (0.89 to 1.14) and +1.52% on its transfer set (1.20 to
   1.83).
5. **Draft-3's lead is in the kinds of text the other two never saw.** Over draft-2: rewriting +9.5%, answers under a
   format constraint +4.9%, SQL +4.7%, summaries of bills +4.5%, tool calls +3.1%. Draft-1 is below the stock draft
   on five of the eighteen new kinds. On the six kinds all three trained on they are within a point and a half of
   each other.
6. **Thinking text holds most of every draft's gain, and draft-1 and draft-2 are level on it.** Under rule A on the
   new test set: +5.30%, +5.48% and +7.92%. On flash-1's eval: +5.86%, +6.05% and +7.48%.
7. **As the file the mesh would load, the order holds.** Exported the way today's file was made, on the new test
   set: the stock draft is 0.24% above today's file, draft-1 0.73%, draft-2 1.36% and draft-3 2.54%. As Q8_0
   files: 1.22%, 1.74%, 2.34% and 3.57%.
8. **Rule C adds to each draft.** On the new test set's default sampler, against today's mesh: the rule alone
   +3.41%, with draft-1 +3.99%, with draft-2 +4.54%, with draft-3 +5.74%. On thinking text: +3.41%, +10.60%,
   +10.72% and +13.89%.
9. **Every draft passes G3 (b), and they differ by a few hundredths.** As 4-bit files on the new test set, on
   flash-1's ring times: today's file projects to 1.91× the no-draft speed, draft-1 to 1.92×, draft-2 to 1.93× and
   draft-3 to 1.96×.

**What it says.** Draft-3 is the draft to keep: it is ahead of draft-2 and of draft-1 on every set with every
interval clear of zero. That is the flash-3 report's own conclusion, and nothing in the two earlier drafts argues
against it. Draft-1 is the weakest on every set, and what it has is mostly on its own six kinds. The three runs
cost $19.06, $7.32 and $50.49 of rented time.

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

<!-- gains -->
| set | rollouts | stock | draft-1 | draft-2 | draft-3 |
|---|---|---|---|---|---|
| flash-1's transfer set | 400 | 2.674 | +0.44% [0.07, 0.79] | +1.29% [0.97, 1.63] | +1.99% [1.65, 2.31] |
| flash-1's eval, all of it | 1,198 | 2.717 | +1.42% [1.26, 1.59] | +1.84% [1.68, 1.99] | +2.44% [2.28, 2.60] |
| flash-1's eval, checking half | 398 | 2.691 | +1.58% [1.26, 1.90] | +2.01% [1.73, 2.29] | +2.63% [2.36, 2.90] |
| new test set | 640 | 2.780 | +0.51% [0.28, 0.72] | +1.11% [0.92, 1.31] | +2.30% [2.07, 2.53] |
| new eval, checking half | 472 | 2.825 | +0.38% [0.16, 0.59] | +1.01% [0.79, 1.23] | +2.51% [2.25, 2.78] |
| new transfer set | 300 | 3.942 | +0.19% [−0.23, 0.60] | +0.27% [−0.17, 0.72] | +0.95% [0.54, 1.34] |
<!-- /gains -->

- **A row holds the three drafts on the same rollouts.** Flash-1's eval is read twice: over all 1,198 rollouts, as
  flash-1 and flash-2 read their own drafts, and over the 398 that chose no checkpoint for any draft, as flash-3
  read its own. The checking half reads 0.16 to 0.19 points higher for every draft, so the two readings order the
  drafts alike.
- **Flash-1's transfer set is the kind no draft trained on.** CNN/DailyMail summaries, 400 rollouts that chose
  nothing for anyone. The three steps there are 0.4, 0.8 and 0.7 points.
- **On the new test and eval sets each draft has a third to a half of the next one's gain.**
- **On tables every draft is near the stock draft**, which already yields 3.94 tokens per pass there. Draft-1's and
  draft-2's intervals include zero.

By sampler profile on the new test set and on flash-1's transfer set, each row on the same rollouts for all three:

<!-- profiles -->
| set |  | rollouts | stock | draft-1 | draft-2 | draft-3 |
|---|---|---|---|---|---|---|
| new test set | greedy text, rule G | 320 | 2.864 | +0.46% [0.14, 0.79] | +1.18% [0.89, 1.47] | +2.58% [2.25, 2.92] |
| new test set | default sampler, rule A | 320 | 2.696 | +0.56% [0.28, 0.85] | +1.03% [0.77, 1.30] | +2.00% [1.70, 2.32] |
| new test set | card sampler, rule A | 123 | 2.872 | +0.35% [−0.14, 0.84] | +0.90% [0.43, 1.35] | +2.07% [1.58, 2.60] |
| new test set | thinking text, rule A | 136 | 2.425 | +5.30% [4.55, 6.05] | +5.48% [4.82, 6.21] | +7.92% [7.04, 8.84] |
| flash-1's transfer set | greedy text, rule G | 200 | 2.752 | +0.31% [−0.22, 0.85] | +1.31% [0.82, 1.81] | +2.12% [1.64, 2.63] |
| flash-1's transfer set | default sampler, rule A | 200 | 2.597 | +0.57% [0.12, 1.04] | +1.27% [0.79, 1.72] | +1.84% [1.37, 2.28] |
| flash-1's transfer set | card sampler, rule A | 74 | 2.685 | +0.56% [−0.46, 1.56] | +1.63% [0.76, 2.49] | +2.45% [1.54, 3.37] |
| flash-1's transfer set | thinking text, rule A | 70 | 2.531 | +6.85% [5.80, 7.90] | +7.30% [6.29, 8.43] | +9.26% [8.04, 10.72] |
<!-- /profiles -->

The page's measure selector has every profile on every set.

## 3. One draft over another

Both drafts of a row on the same rollouts, one against the other:

<!-- steps -->
| one draft over another | read on | rollouts | rules G and A | thinking text, rule A |
|---|---|---|---|---|
| draft-1 over the stock draft | flash-1's transfer set | 400 | +0.44% [0.07, 0.79] | +6.85% [5.80, 7.90] |
| draft-1 over the stock draft | flash-1's eval, all of it | 1,198 | +1.42% [1.26, 1.59] | +5.86% [5.29, 6.45] |
| draft-1 over the stock draft | flash-1's eval, checking half | 398 | +1.58% [1.26, 1.90] | +5.86% [5.29, 6.46] |
| draft-1 over the stock draft | new test set | 640 | +0.51% [0.28, 0.72] | +5.30% [4.55, 6.05] |
| draft-1 over the stock draft | new eval, checking half | 472 | +0.38% [0.16, 0.59] | +5.18% [4.26, 6.16] |
| draft-1 over the stock draft | new transfer set | 300 | +0.19% [−0.23, 0.60] | +7.73% [6.39, 9.17] |
| draft-2 over draft-1 | flash-1's transfer set | 400 | +0.81% [0.56, 1.06] | +0.43% [−0.04, 0.87] |
| draft-2 over draft-1 | flash-1's eval, all of it | 1,198 | +0.42% [0.30, 0.53] | +0.20% [0.00, 0.40] |
| draft-2 over draft-1 | flash-1's eval, checking half | 398 | +0.39% [0.20, 0.59] | +0.20% [0.00, 0.41] |
| draft-2 over draft-1 | new test set | 640 | +0.60% [0.46, 0.73] | +0.17% [−0.09, 0.43] |
| draft-2 over draft-1 | new eval, checking half | 472 | +0.63% [0.48, 0.78] | +0.24% [−0.11, 0.60] |
| draft-2 over draft-1 | new transfer set | 300 | +0.08% [−0.22, 0.40] | +0.30% [−0.22, 0.87] |
| draft-3 over draft-2 | flash-1's transfer set | 400 | +0.68% [0.40, 0.95] | +1.83% [1.25, 2.42] |
| draft-3 over draft-2 | flash-1's eval, all of it | 1,198 | +0.59% [0.48, 0.71] | +1.34% [1.11, 1.57] |
| draft-3 over draft-2 | flash-1's eval, checking half | 398 | +0.60% [0.41, 0.80] | +1.34% [1.11, 1.57] |
| draft-3 over draft-2 | new test set | 640 | +1.17% [0.98, 1.36] | +2.31% [1.91, 2.78] |
| draft-3 over draft-2 | new eval, checking half | 472 | +1.48% [1.23, 1.76] | +2.78% [2.29, 3.34] |
| draft-3 over draft-2 | new transfer set | 300 | +0.68% [0.29, 1.02] | +1.48% [0.88, 2.03] |
| draft-3 over draft-1 | flash-1's transfer set | 400 | +1.52% [1.20, 1.83] | +2.29% [1.70, 2.91] |
| draft-3 over draft-1 | flash-1's eval, all of it | 1,198 | +1.01% [0.89, 1.14] | +1.55% [1.29, 1.82] |
| draft-3 over draft-1 | flash-1's eval, checking half | 398 | +0.99% [0.79, 1.20] | +1.55% [1.29, 1.82] |
| draft-3 over draft-1 | new test set | 640 | +1.77% [1.56, 1.99] | +2.49% [2.00, 3.01] |
| draft-3 over draft-1 | new eval, checking half | 472 | +2.12% [1.87, 2.40] | +3.03% [2.45, 3.67] |
| draft-3 over draft-1 | new transfer set | 300 | +0.76% [0.38, 1.12] | +1.78% [1.10, 2.50] |
<!-- /steps -->

- **Draft-1 to draft-2 changed the recipe and kept the text.** Steps an eighth the size at a fifth of the rate, five
  times as many of them, a longer warm-up, the embedding table frozen, float32 checkpoints, and a loss on the
  distribution the mesh draws from. Under rules G and A that bought 0.4 to 0.8 points on every set but the tables,
  where the two are level: +0.08% (−0.22 to 0.40). Under rule C, with the draft drawn at the target's temperature,
  it bought more on flash-1's sets: +0.94% on eval (0.84 to 1.03) and +1.57% on transfer (1.36 to 1.78).
- **Draft-2 to draft-3 changed the text and kept the recipe.** 22.2M tokens in place of 2.14M, 24 kinds in place of
  six, one pass in place of two, inputs of up to 4,096 tokens, and the weights averaged. On flash-1's sets, whose
  kinds draft-2 already had, that is 0.6 to 0.7 points for 3.4 doublings of the text. On the new sets, which hold
  kinds draft-2 never saw, it is 1.2 to 1.5.
- **The two steps add up.** Draft-3 over draft-1 is +1.77% on the new test set where the steps are +0.60% and
  +1.17%, and +1.52% on flash-1's transfer set where they are +0.81% and +0.68%.
- **Thinking text moved with the text and not with the recipe**: +0.2 to +0.4 points from draft-1 to draft-2, each
  interval reaching zero, and +1.3 to +2.8 from draft-2 to draft-3, whose recording has 8.1M tokens of it where
  flash-1's has 0.5M.

## 4. Thinking text

Under rule A, which the primary score does not read:

<!-- thinking -->
| set | rollouts | stock | draft-1 | draft-2 | draft-3 |
|---|---|---|---|---|---|
| flash-1's transfer set | 70 | 2.531 | +6.85% [5.80, 7.90] | +7.30% [6.29, 8.43] | +9.26% [8.04, 10.72] |
| flash-1's eval, checking half | 230 | 2.445 | +5.86% [5.29, 6.45] | +6.05% [5.51, 6.59] | +7.48% [6.87, 8.09] |
| new test set | 136 | 2.425 | +5.30% [4.55, 6.05] | +5.48% [4.82, 6.21] | +7.92% [7.04, 8.84] |
| new eval, checking half | 95 | 2.374 | +5.18% [4.26, 6.16] | +5.43% [4.63, 6.30] | +8.35% [7.40, 9.46] |
| new transfer set | 46 | 3.090 | +7.73% [6.39, 9.17] | +8.05% [6.72, 9.61] | +9.65% [8.22, 11.37] |
<!-- /thinking -->

No checkpoint was chosen on thinking rollouts, so on flash-1's eval the checking half holds all 230 of them. Every
draft gains 5 to 10% here, where on ordinary text the best has 2.6%. Draft-1 and draft-2 are level on every set,
inside each other's intervals. Against them on the same rollouts (section 3) draft-3 is 1.3 to 2.8% above draft-2
and 1.6 to 3.0% above draft-1.

## 5. By kind of text

Over the stock draft on the new test set and the checking half of the new eval together, 1,112 rollouts, where
draft-1 has +0.45% [0.30, 0.61], draft-2 +1.07% [0.92, 1.21] and draft-3 +2.39% [2.21, 2.56]:

<!-- kinds -->
| kind | rollouts | stock | draft-1 | draft-2 | draft-3 | draft-3 over draft-2 |
|---|---|---|---|---|---|---|
| `smol_rewrite` | 32 | 2.71 | −0.57% | +0.45% | +10.15% | +9.52% [6.84, 12.62] |
| `smol_constraints` | 32 | 2.21 | −1.35% | −0.08% | +4.77% | +4.92% [2.60, 6.84] |
| `text_to_sql` | 36 | 3.46 | +2.31% | +1.58% | +6.30% | +4.65% [2.87, 6.12] |
| `billsum` | 30 | 2.69 | +0.21% | +1.32% | +5.86% | +4.46% [3.49, 5.51] |
| `nemotron_tool` | 60 | 3.53 | +1.67% | +1.91% | +5.11% | +3.13% [1.51, 4.79] |
| `wildchat_en` | 76 | 2.54 | +0.43% | +0.89% | +3.53% | +2.63% [1.70, 3.85] |
| `systemchats` | 50 | 2.43 | −0.01% | +0.67% | +3.02% | +2.40% [1.59, 3.27] |
| `nemotron_stem` | 70 | 3.28 | −0.69% | −0.03% | +1.75% | +1.79% [1.33, 2.23] |
| `agentinstruct_logic` | 36 | 3.16 | +1.18% | +1.56% | +3.10% | +1.53% [1.03, 2.02] |
| `wildchat_east` | 74 | 2.37 | +0.05% | +0.65% | +2.14% | +1.46% [0.95, 1.94] |
| `rag12000` | 34 | 3.37 | +0.83% | +0.40% | +1.72% | +1.31% [−0.01, 2.39] |
| `agentinstruct_rc` | 36 | 2.81 | +0.04% | +0.80% | +2.10% | +1.26% [0.79, 1.77] |
| `agentinstruct_code` | 54 | 3.64 | +0.46% | +1.01% | +2.10% | +1.08% [0.68, 1.49] |
| `wildchat_mid` | 68 | 2.34 | +0.78% | +1.24% | +2.21% | +0.95% [0.52, 1.47] |
| `wildchat_west` | 82 | 2.48 | +0.48% | +1.41% | +2.31% | +0.88% [0.51, 1.27] |
| `agentinstruct_creative` | 52 | 2.57 | +0.24% | +1.04% | +1.66% | +0.61% [0.25, 1.02] |
| `numinamath` | 66 | 3.73 | −0.20% | +0.50% | +1.01% | +0.50% [0.14, 0.89] |
| `agentinstruct_edit` | 32 | 3.24 | +0.86% | +1.38% | +1.27% | −0.11% [−0.95, 0.61] |
| `ultrachat` (all three) | 44 | 2.43 | +1.10% | +1.45% | +2.55% | +1.06% [0.43, 1.85] |
| `aya` (all three) | 20 | 2.39 | +0.71% | +1.40% | +2.14% | +0.70% [−0.06, 1.68] |
| `gsm8k` (all three) | 32 | 4.00 | +3.32% | +3.01% | +3.71% | +0.68% [−0.23, 1.79] |
| `magicoder` (all three) | 44 | 3.63 | +2.53% | +2.13% | +2.27% | +0.14% [−0.47, 0.78] |
| `dolly` (all three) | 20 | 2.61 | +2.22% | +2.36% | +2.42% | +0.06% [−0.57, 0.77] |
| `oasst2` (all three) | 32 | 2.46 | +0.85% | +1.88% | +1.63% | −0.22% [−1.04, 0.56] |
<!-- /kinds -->

"All three" marks the six kinds every draft trained on. A kind has 20 to 82 rollouts, so its own interval is wide.

- **Draft-1 is below the stock draft on five of the eighteen new kinds**: rewriting, format constraints, science
  questions, competition maths and chat under a system prompt. Only science questions are clearly below, −0.69%
  [−1.07, −0.32]. It is clearly above on six, SQL and tool calls among them.
- **Draft-2 is clearly ahead of draft-1 on twelve of the eighteen new kinds and never clearly behind.** On the six
  kinds both trained on, only on questions to an assistant.
- **Sixteen of the eighteen new kinds have draft-3 clearly ahead of draft-2**, one more is ahead with an interval
  that touches zero, and editing a supplied text is level.
- **On the six kinds all three trained on, draft-3 leads draft-2 by a point at most**, and only on synthetic chat is
  the lead outside its interval. Ten times the text gave these kinds 3.7 times as much of their own, 7.93M tokens
  for 2.14M.

## 6. As the file the mesh would load

Each file through llama.cpp at the mesh's pinned tag, over the file the mesh loads today, bartowski's Q4_K_M of the
stock draft (580 MB):

<!-- files -->
| file | MB | set | stock | draft-1 | draft-2 | draft-3 |
|---|---|---|---|---|---|---|
| Q4_K_M, the kit's export | 568 | new test set | +0.24% [0.12, 0.36] | +0.73% [0.49, 0.96] | +1.36% [1.14, 1.58] | +2.54% [2.31, 2.78] |
| Q4_K_M, the kit's export | 568 | flash-1's eval, checking half | +0.23% [0.03, 0.41] | +1.69% [1.33, 2.03] | +2.12% [1.80, 2.42] | +2.72% [2.38, 3.05] |
| Q4_K_M, the kit's export | 568 | flash-1's transfer set | +0.14% [−0.08, 0.38] | +0.65% [0.27, 1.04] | +1.66% [1.32, 2.01] | +2.45% [2.10, 2.79] |
| Q8_0 | 812 | new test set | +1.22% [1.05, 1.38] | +1.74% [1.52, 1.96] | +2.34% [2.13, 2.55] | +3.57% [3.33, 3.81] |
| Q8_0 | 812 | flash-1's eval, checking half | +1.23% [1.00, 1.47] | +2.87% [2.50, 3.23] | +3.35% [3.01, 3.68] | +3.93% [3.57, 4.27] |
| Q8_0 | 812 | flash-1's transfer set | +1.14% [0.87, 1.42] | +1.58% [1.20, 1.97] | +2.47% [2.13, 2.83] | +3.11% [2.74, 3.48] |
| float32 weights, in PyTorch |  | new test set | +1.23% [1.06, 1.39] | +1.74% [1.52, 1.96] | +2.35% [2.14, 2.57] | +3.54% [3.31, 3.79] |
| float32 weights, in PyTorch |  | flash-1's eval, checking half | +1.28% [1.05, 1.51] | +2.94% [2.58, 3.30] | +3.32% [2.98, 3.65] | +3.94% [3.60, 4.26] |
| float32 weights, in PyTorch |  | flash-1's transfer set | +1.11% [0.83, 1.40] | +1.56% [1.19, 1.96] | +2.42% [2.07, 2.80] | +3.12% [2.75, 3.49] |
<!-- /files -->

Over the stock draft's file of the same kind, and on thinking text over today's file:

<!-- files_like -->
| file | set | draft-1, like for like | draft-2, like for like | draft-3, like for like | draft-1, thinking text | draft-2, thinking text | draft-3, thinking text |
|---|---|---|---|---|---|---|---|
| Q4_K_M, the kit's export | new test set | +0.49% | +1.11% | +2.29% | +5.54% | +5.57% | +7.72% |
| Q4_K_M, the kit's export | flash-1's eval, checking half | +1.46% | +1.89% | +2.48% | +5.79% | +6.02% | +7.30% |
| Q4_K_M, the kit's export | flash-1's transfer set | +0.51% | +1.52% | +2.31% | +6.69% | +7.26% | +9.16% |
| Q8_0 | new test set | +0.52% | +1.11% | +2.33% | +6.32% | +6.50% | +8.94% |
| Q8_0 | flash-1's eval, checking half | +1.62% | +2.09% | +2.67% | +6.48% | +6.77% | +8.18% |
| Q8_0 | flash-1's transfer set | +0.44% | +1.31% | +1.94% | +7.57% | +7.87% | +9.88% |
| float32 weights, in PyTorch | new test set | +0.51% | +1.11% | +2.29% | +6.32% | +6.51% | +8.97% |
| float32 weights, in PyTorch | flash-1's eval, checking half | +1.64% | +2.01% | +2.62% | +6.51% | +6.76% | +8.19% |
| float32 weights, in PyTorch | flash-1's transfer set | +0.44% | +1.29% | +1.99% | +7.44% | +7.97% | +9.95% |
<!-- /files_like -->

- **Every draft keeps its gain as a file.** Like for like on the new test set, the 4-bit files have +0.49%, +1.11%
  and +2.29% where the float32 weights have +0.51%, +1.11% and +2.29%.
- **These figures read higher than section 2's** because today's 4-bit file is 1.2% under the stock draft's own
  weights, and every row of the first table is over that file.
- **Four bits cost each draft about a point**, and eight bits cost nothing: the Q8_0 rows are the float32 rows.
- **Draft-1's files were made for this**, with the kit's export as flash-3 made the others: an importance matrix
  of flash-3's train text and today's mix of precisions. Its 4-bit file picks the bf16 file's top token at 92.2%
  of positions and its Q8_0 file at 98.9%; draft-3's do at 93.3% and 99.2%. bf16 files are left out of the table:
  flash-3 read them within 0.03% of the float32 weights for the other drafts, and draft-1's was not replayed.

## 7. Rule C

Rule C lets the draft be drawn at a temperature of its own, and needs a new Pick in the mesh. A replay holds each
draft at 0.3 to 0.8 of the rollout's temperature; the best is chosen on selection rollouts and read on the others.
Against today's mesh, which is the stock draft under rule A:

<!-- rule -->
| set | text | the rule alone, stock draft | draft-1 alone, rule A | draft-2 alone, rule A | draft-3 alone, rule A | draft-1 and the rule | draft-2 and the rule | draft-3 and the rule |
|---|---|---|---|---|---|---|---|---|
| flash-1's transfer set | default sampler | +3.11% | +0.66% | +1.27% | +1.84% | +4.04% | +4.79% | +5.33% |
| flash-1's transfer set | thinking text | +2.82% | +6.77% | +7.30% | +9.26% | +10.63% | +11.06% | +13.11% |
| flash-1's eval, checking half | default sampler | +2.75% | +1.40% | +1.78% | +2.29% | +4.27% | +4.60% | +5.25% |
| flash-1's eval, checking half | thinking text | +3.13% | +5.80% | +6.05% | +7.48% | +10.65% | +10.79% | +12.66% |
| new test set | default sampler | +3.41% | +0.56% | +1.03% | +2.00% | +3.99% | +4.54% | +5.74% |
| new test set | thinking text | +3.41% | +5.30% | +5.48% | +7.92% | +10.60% | +10.72% | +13.89% |
| new eval, checking half | default sampler | +3.54% | +0.51% | +1.05% | +2.37% | +3.93% | +4.50% | +6.16% |
| new eval, checking half | thinking text | +3.59% | +5.18% | +5.43% | +8.35% | +10.57% | +10.83% | +14.76% |
| new transfer set | default sampler | +2.42% | +0.52% | +0.76% | +1.26% | +2.68% | +2.68% | +3.54% |
| new transfer set | thinking text | +2.31% | +7.73% | +8.05% | +9.65% | +12.99% | +13.15% | +15.48% |
<!-- /rule -->

The temperature each was read at, as a share of the rollout's:

<!-- rule_at -->
| set | text | stock draft | draft-1 | draft-2 | draft-3 |
|---|---|---|---|---|---|
| flash-1's transfer set | default sampler | 0.4 | 0.5 | 0.6 | 0.5 |
| flash-1's transfer set | thinking text | 0.5 | 0.6 | 0.7 | 0.7 |
| flash-1's eval, checking half | default sampler | 0.4 | 0.5 | 0.6 | 0.5 |
| flash-1's eval, checking half | thinking text | 0.5 | 0.6 | 0.7 | 0.7 |
| new test set | default sampler | 0.5 | 0.5 | 0.6 | 0.6 |
| new test set | thinking text | 0.5 | 0.6 | 0.7 | 0.7 |
| new eval, checking half | default sampler | 0.5 | 0.5 | 0.6 | 0.6 |
| new eval, checking half | thinking text | 0.5 | 0.6 | 0.7 | 0.7 |
| new transfer set | default sampler | 0.5 | 0.5 | 0.6 | 0.6 |
| new transfer set | thinking text | 0.5 | 0.6 | 0.7 | 0.7 |
<!-- /rule_at -->

Flash-1's selection rollouts hold no thinking text, so on flash-1's sets thinking text is read at the temperatures
chosen on the new eval's selecting half. A draft's rule A column is on the same replay as its rule C column; for
draft-1 on flash-1's sets that is this Mac's replay and not flash-1's own, which is why it differs from section 2
by up to a tenth of a point.

- **The rule and the draft add, for all three.** On the new test set's default sampler the rule is worth 3.4% alone
  and each draft keeps what it has under rule A on top of it.
- **On thinking text draft-1 and draft-2 are level under rule C too**, +10.60% and +10.72% on the new test set, and
  draft-3 is three points above.

Flash-1 and flash-2 read rule C with the draft drawn at the target's temperature. Read that way on all of flash-1's
eval, against the stock draft under rule A:

<!-- rule_t1 -->
| text | rollouts | the rule alone, stock draft | draft-1 and the rule | draft-2 and the rule |
|---|---|---|---|---|
| default sampler | 599 | −2.99% | +0.52% | +2.03% |
| thinking text | 230 | −1.54% | +7.64% | +8.81% |
<!-- /rule_t1 -->

At the target's temperature the rule costs the stock draft 3%, draft-1 makes that up and draft-2 turns it into a
gain. The draft's own temperature is what makes the rule pay with any draft, the stock one included.

## 8. Speed on the ring

No draft has run on a ring. These are flash-1's ring times, a pass of 112.6 ms and a draft step of 4.38 ms, with
each draft's tokens per pass at 4 drafted tokens: the mean of greedy text under rule G and the default sampler under
rule A. Without a draft the ring wrote 10.57 tokens a second.

<!-- ring -->
| draft | as | read on | against no draft | tokens a second |
|---|---|---|---|---|
| stock draft | float weights | flash-1's eval, all of it | 1.887× | 19.94 |
| draft-1 | float weights | flash-1's eval, all of it | 1.914× | 20.23 |
| draft-2 | float weights | flash-1's eval, all of it | 1.922× | 20.30 |
| draft-3 | float weights | flash-1's eval, all of it | 1.933× | 20.42 |
| stock draft | today's file | flash-1's eval, all of it | 1.864× | 19.70 |
| stock draft | Q4_K_M, the kit's export | flash-1's eval, all of it | 1.867× | 19.73 |
| draft-1 | Q4_K_M, the kit's export | flash-1's eval, all of it | 1.893× | 20.00 |
| draft-2 | Q4_K_M, the kit's export | flash-1's eval, all of it | 1.902× | 20.11 |
| draft-3 | Q4_K_M, the kit's export | flash-1's eval, all of it | 1.913× | 20.21 |
| draft-1 | Q8_0, if its step costs a 4-bit step | flash-1's eval, all of it | 1.913× | 20.22 |
| draft-3 | Q8_0, if its step costs a 4-bit step | flash-1's eval, all of it | 1.933× | 20.42 |
| stock draft | float weights | new test set | 1.931× | 20.41 |
| draft-1 | float weights | new test set | 1.941× | 20.50 |
| draft-2 | float weights | new test set | 1.952× | 20.63 |
| draft-3 | float weights | new test set | 1.975× | 20.87 |
| stock draft | today's file | new test set | 1.908× | 20.16 |
| stock draft | Q4_K_M, the kit's export | new test set | 1.912× | 20.20 |
| draft-1 | Q4_K_M, the kit's export | new test set | 1.921× | 20.30 |
| draft-2 | Q4_K_M, the kit's export | new test set | 1.933× | 20.42 |
| draft-3 | Q4_K_M, the kit's export | new test set | 1.956× | 20.67 |
| draft-1 | Q8_0, if its step costs a 4-bit step | new test set | 1.941× | 20.51 |
| draft-3 | Q8_0, if its step costs a 4-bit step | new test set | 1.976× | 20.88 |
<!-- /ring -->

A 4-bit file is about a point under its float weights, so the float rows and the file rows are not on one footing.
G3 (b) asks for 1.2× and every row passes it. From today's file to draft-3's is 2.5% of speed, to draft-2's 1.3%
and to draft-1's 0.7%.

## 9. The gate and the cost

<!-- gate -->
|  | flash-1's eval, all of it | flash-1's eval, checking half | flash-1's transfer set | G3 (a): +10% and +5% | run, rented time |
|---|---|---|---|---|---|
| draft-1 | +1.42% | +1.58% | +0.44% | fails | $19.06 |
| draft-2 | +1.84% | +2.01% | +1.29% | fails | $7.32 |
| draft-3 | +2.44% | +2.63% | +1.99% | fails | $50.49 |
<!-- /gate -->

Flash-1 and flash-2 read the gate on all of flash-1's eval and flash-3 on its checking half; either way no draft
has a third of it. The three pilots cost $76.87 of rented time together. Flash-3's report puts the slope at 0.3
points a doubling of the text, so +10% is out of reach of any amount this project would record.

## 10. What was run for this, and what is not measured

On 5 December, on this Mac, with nothing rented ([`replays.sh`](replays.sh); everything is in `runs/comparison` on
the SSD):

- **The kit's export of draft-1** (`draftkit export --calib`): bf16, Q8_0 and the 4-bit file with an importance
  matrix of flash-3's train text and today's mix of precisions. 20 minutes.
- **A float32 replay of draft-1 over flash-3's eval, test and transfer rollouts**, 2,620 of them, with every draft
  temperature of rule C. 79 minutes.
- **The same over flash-1's eval and transfer rollouts**, 2,198 of them. Flash-1's own replay of them has rule C at
  the target's temperature only. 58 minutes. Under rules G and A it reads what flash-1's replay read: 2.757 tokens
  per pass on eval and 2.686 on transfer, where flash-1 had 2.756 and 2.687.
- **Its 4-bit and Q8_0 files through llama.cpp** over the new test set, 17 and 19 minutes, and over flash-1's
  sets, 42 and 37 minutes.

The two float32 replays ran one after the other with the file replays beside them, 2 hours 17 minutes in all; each
would take about half as long alone. [`readings.py`](readings.py) then read these replays and the pilots' own.

Still not measured:

- **Any draft in a consumer of the mesh, or on a ring.** As in the flash-3 report's section 11: every speed here is
  a projection.
- **Draft-1's bf16 file**, which was made and not replayed (section 6).

## 11. How each number was made

[`readings.py`](readings.py) reads the raw replays, with the SSD connected, and writes
[`readings.json`](readings.json): what no pilot's analysis had read. [`compare.py`](compare.py) needs no SSD: it
puts those readings beside the pilots' own figures, writes the page's seven datasets to `page/data/`, each with the
script as its note of origin, and writes this report's tables between their markers. The words are written by hand.

```sh
uv run python reports/comparison/readings.py    # two minutes, the SSD connected
uv run python reports/comparison/compare.py
```

| figures | from |
|---|---|
| draft-1 on flash-1's transfer set and on all of its eval; draft-2 over draft-1 there; draft-2 on all of flash-1's eval | [`reports/flash-2/data.json`](../flash-2/data.json): `flash1` (flash-1's own replays), `versus`, `primary`, `gains` |
| draft-3 over stock; draft-2 on the new sets and on the checking half of flash-1's eval; draft-3 over draft-2; by kind | [`reports/flash-3/data.json`](../flash-3/data.json): `arms.a1-lk.ema`, `baselines.lk-served`, `gguf.old.*.float32.tuned_vs_stock`, `pairs.flash2` |
| draft-1 on the checking half of flash-1's eval, draft-3 on all of it, and the steps there; draft-3 over draft-1; draft-1 on the new sets, by kind, under rule C and as files; speed where no pilot projected it | [`readings.json`](readings.json) |
| the other drafts' files and their speed | flash-3's page datasets, [`files.json`](../flash-3/page/data/files.json) and [`ring.json`](../flash-3/page/data/ring.json) |
| speed as float weights on flash-1's eval | `projection.best` of flash-2's file; for draft-1, the "Level 3" table of [`reports/flash-1/report.md`](../flash-1/report.md) |
| cost | flash-1's report, flash-2's `machines`, flash-3's [`machines.json`](../flash-3/page/data/machines.json) |

- **A replay is read with flash-3's functions.** `readings.py` imports `read`, `versus` and the selecting rollouts
  from [`reports/flash-3/analysis.py`](../flash-3/analysis.py), so a gain, its interval and the temperatures of rule
  C are made as that report's were.
- **Which replays stand for a draft.** On flash-1's sets draft-1 is read from flash-1's own replays and draft-3
  from flash-3's trainer. This Mac's float32 replay of draft-1 there, made for rule C, reads the same: +1.44% on
  all of flash-1's eval where flash-1's own has +1.42%, +1.64% for +1.58% on the checking half, and +0.44% on the
  transfer set either way. Draft-2 has two readings there, flash-2's own on its trainer and flash-3's on this Mac,
  and a row uses the one made beside the other drafts of the row: on the transfer set they are +1.295% and +1.294%.
  On the new sets draft-1, draft-2 and the stock draft were replayed on this Mac and draft-3 on its trainer; the
  trainer and this Mac read the stock draft 0.01% apart.
- **The stock draft was replayed in each run.** `compare.py` refuses a row whose drafts do not share their number of
  rollouts or whose stock replays differ by more than 0.1%; they differ by 0.04% at most.
- **Figures from flash-2's file are kept to four places**, since that file holds them unrounded and a figure
  rounded twice can print a hundredth off its own report.
- **Rule C at the target's temperature** is each draft's tokens per pass under rule C over the stock draft's under
  rule A, on the same replay's rows.

The page is a Dashboard-type artifact. Its source is [`page/index.html`](page/index.html), and
[`page/assets.json`](page/assets.json) maps each dataset to its uploaded file.
