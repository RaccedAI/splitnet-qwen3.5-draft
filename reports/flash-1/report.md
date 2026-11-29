# Draft against no draft: run flash-1

Built 2026-11-27 10:24 from runs/flash-1.

## Summary

|  | Tokens per pass, gamma = 4 (G greedy, A, C default) | llama.cpp tokens/s (greedy, default) | Projected mesh tokens/s (G, A) |
|---|---|---|---|
| none | 1 | - | 10.57 |
| pilot | 2.85, 2.66, 2.64 | - | 20.89 (gamma 4), 19.56 (gamma 4) |
| stock | 2.80, 2.63, 2.55 | - | 20.57 (gamma 4), 19.31 (gamma 4) |

## Tokens per pass by draft length (eval, 95% intervals)

Profile greedy, rule G:

| gamma | pilot | stock |
|---|---|---|
| 1 | 1.72 [1.70, 1.73] | 1.71 [1.70, 1.72] |
| 2 | 2.23 [2.20, 2.26] | 2.21 [2.18, 2.24] |
| 3 | 2.59 [2.55, 2.64] | 2.56 [2.52, 2.60] |
| 4 | 2.85 [2.79, 2.91] | 2.80 [2.75, 2.87] |
| 5 | 3.04 [2.97, 3.12] | 2.98 [2.92, 3.06] |
| 6 | 3.18 [3.10, 3.27] | 3.12 [3.04, 3.21] |
| 8 | 3.37 [3.27, 3.48] | 3.29 [3.20, 3.40] |
| 12 | 3.56 [3.44, 3.70] | 3.46 [3.36, 3.60] |
| 16 | 3.64 [3.52, 3.80] | 3.54 [3.42, 3.69] |

Profile mesh-default, rule A:

| gamma | pilot | stock |
|---|---|---|
| 1 | 1.68 [1.67, 1.69] | 1.67 [1.66, 1.68] |
| 2 | 2.14 [2.12, 2.17] | 2.12 [2.10, 2.15] |
| 3 | 2.45 [2.41, 2.50] | 2.43 [2.39, 2.47] |
| 4 | 2.66 [2.61, 2.73] | 2.63 [2.58, 2.69] |
| 5 | 2.82 [2.75, 2.89] | 2.78 [2.71, 2.85] |
| 6 | 2.93 [2.86, 3.01] | 2.88 [2.81, 2.96] |
| 8 | 3.07 [2.99, 3.17] | 3.02 [2.94, 3.11] |
| 12 | 3.21 [3.11, 3.33] | 3.14 [3.05, 3.25] |
| 16 | 3.27 [3.16, 3.40] | 3.20 [3.09, 3.32] |

Profile mesh-default, rule C:

| gamma | pilot | stock |
|---|---|---|
| 1 | 1.68 [1.66, 1.69] | 1.66 [1.64, 1.67] |
| 2 | 2.13 [2.11, 2.16] | 2.08 [2.06, 2.11] |
| 3 | 2.44 [2.40, 2.48] | 2.37 [2.33, 2.41] |
| 4 | 2.64 [2.59, 2.71] | 2.55 [2.50, 2.61] |
| 5 | 2.79 [2.73, 2.87] | 2.68 [2.63, 2.75] |
| 6 | 2.90 [2.83, 2.99] | 2.78 [2.71, 2.86] |
| 8 | 3.04 [2.96, 3.14] | 2.90 [2.82, 2.99] |
| 12 | 3.17 [3.07, 3.29] | 3.00 [2.92, 3.11] |
| 16 | 3.23 [3.12, 3.36] | 3.05 [2.95, 3.16] |

## Accepted share by position in the draft (eval, gamma = 4)

| arm | profile/rule | position 1 | position 2 | position 3 | position 4 |
|---|---|---|---|---|---|
| pilot | greedy/G | 0.6791 | 0.7295 | 0.7603 | 0.7968 |
| pilot | mesh-default/A | 0.6375 | 0.6989 | 0.7376 | 0.7822 |
| pilot | mesh-default/C | 0.6326 | 0.6948 | 0.7366 | 0.7808 |
| stock | greedy/G | 0.6715 | 0.7203 | 0.7534 | 0.7886 |
| stock | mesh-default/A | 0.6302 | 0.6945 | 0.7306 | 0.7714 |
| stock | mesh-default/C | 0.6123 | 0.6779 | 0.7207 | 0.7653 |

## By source and profile (tau(4), rule G on greedy, else A)

| split | source | profile | pilot | stock |
|---|---|---|---|---|
| eval | aya | card-instruct | 2.45 [2.37, 2.54] | 2.44 [2.35, 2.53] |
| eval | aya | greedy | 2.39 [2.31, 2.47] | 2.37 [2.28, 2.45] |
| eval | aya | mesh-default | 2.17 [2.10, 2.25] | 2.15 [2.08, 2.23] |
| eval | aya | thinking | 2.39 [2.26, 2.54] | 2.32 [2.19, 2.46] |
| eval | dolly | card-instruct | 2.55 [2.45, 2.66] | 2.52 [2.41, 2.65] |
| eval | dolly | greedy | 2.62 [2.54, 2.70] | 2.57 [2.51, 2.66] |
| eval | dolly | mesh-default | 2.47 [2.40, 2.55] | 2.43 [2.36, 2.50] |
| eval | dolly | thinking | 2.30 [2.18, 2.47] | 2.17 [2.05, 2.32] |
| eval | gsm8k | card-instruct | 4.05 [3.84, 4.23] | 3.95 [3.75, 4.12] |
| eval | gsm8k | greedy | 4.16 [4.03, 4.27] | 4.02 [3.91, 4.12] |
| eval | gsm8k | mesh-default | 4.01 [3.90, 4.12] | 3.92 [3.82, 4.02] |
| eval | gsm8k | thinking | 3.58 [3.44, 3.77] | 3.13 [2.98, 3.29] |
| eval | magicoder | card-instruct | 3.76 [3.60, 3.92] | 3.70 [3.54, 3.86] |
| eval | magicoder | greedy | 3.87 [3.80, 3.95] | 3.77 [3.71, 3.86] |
| eval | magicoder | mesh-default | 3.65 [3.54, 3.77] | 3.57 [3.47, 3.68] |
| eval | magicoder | thinking | 3.03 [2.87, 3.18] | 2.84 [2.67, 3.00] |
| eval | oasst2 | card-instruct | 2.56 [2.43, 2.72] | 2.54 [2.41, 2.70] |
| eval | oasst2 | greedy | 2.59 [2.51, 2.68] | 2.57 [2.49, 2.65] |
| eval | oasst2 | mesh-default | 2.41 [2.34, 2.49] | 2.39 [2.32, 2.47] |
| eval | oasst2 | thinking | 2.39 [2.26, 2.55] | 2.31 [2.18, 2.47] |
| eval | ultrachat | card-instruct | 2.58 [2.42, 2.76] | 2.55 [2.40, 2.72] |
| eval | ultrachat | greedy | 2.54 [2.46, 2.63] | 2.50 [2.43, 2.59] |
| eval | ultrachat | mesh-default | 2.38 [2.32, 2.47] | 2.36 [2.29, 2.44] |
| eval | ultrachat | thinking | 2.18 [2.05, 2.31] | 2.06 [1.95, 2.19] |
| transfer | cnn_dailymail | card-instruct | 2.70 [2.62, 2.78] | 2.69 [2.61, 2.77] |
| transfer | cnn_dailymail | greedy | 2.76 [2.70, 2.83] | 2.75 [2.69, 2.82] |
| transfer | cnn_dailymail | mesh-default | 2.61 [2.56, 2.67] | 2.60 [2.54, 2.65] |
| transfer | cnn_dailymail | thinking | 2.70 [2.60, 2.81] | 2.53 [2.42, 2.64] |

## eval against transfer (tau(4))

| arm | profile/rule | eval | transfer |
|---|---|---|---|
| pilot | greedy/G | 2.85 [2.79, 2.91] | 2.76 [2.70, 2.83] |
| pilot | mesh-default/A | 2.66 [2.61, 2.73] | 2.61 [2.56, 2.67] |
| pilot | mesh-default/C | 2.64 [2.59, 2.71] | 2.61 [2.56, 2.67] |
| stock | greedy/G | 2.80 [2.75, 2.87] | 2.75 [2.69, 2.82] |
| stock | mesh-default/A | 2.63 [2.58, 2.69] | 2.60 [2.54, 2.65] |
| stock | mesh-default/C | 2.55 [2.50, 2.61] | 2.53 [2.48, 2.59] |

## Sweep and learning curve

Best: {'run': 'mix-lr1e-05', 'loss': 'mix', 'lr': 1e-05, 'score': 2.782338466944597, 'checkpoint': 'mix-lr1e-05/ckpt-000120'}

| run | loss | lr | primary score |
|---|---|---|---|
| kl | {"w_kl": 1.0, "w_tv": 0.0, "w_ce": 0.0} | 2e-05 | 2.7542 |
| tv | {"w_kl": 0.0, "w_tv": 1.0, "w_ce": 0.0} | 2e-05 | 2.7484 |
| mix | {"w_kl": 0.5, "w_tv": 0.5, "w_ce": 0.0} | 2e-05 | 2.758 |
| mix-ce | {"w_kl": 0.5, "w_tv": 0.5, "w_ce": 0.2} | 2e-05 | 2.7562 |
| mix-lr1e-05 | {"w_kl": 0.5, "w_tv": 0.5, "w_ce": 0.0} | 1e-05 | 2.7823 |
| mix-lr5e-05 | {"w_kl": 0.5, "w_tv": 0.5, "w_ce": 0.0} | 5e-05 | 2.6947 |

| share of pilot | tokens | primary score |
|---|---|---|
| 0.125 | 280107 | 2.7599 |
| 0.25 | 554446 | 2.7671 |
| 0.5 | 1068445 | 2.7714 |
| 1.0 | 2139524 | 2.7823 |

Gain per doubling: [0.0026, 0.0015, 0.0039]; suggested full size: 2139524 tokens.

## Level 3: projection onto the ring

No draft: 10.57 tokens/s. Draft step 4.379 ms, rollback 0.0 ms (assumed), the head's output layer 1.235 ms a row. G3 (b): 1.914x, passes.

| arm, profile/rule | best gamma | tokens per pass | tokens/s | against no draft |
|---|---|---|---|---|
| pilot card-instruct/A | 4 | 2.85 | 20.91 | 1.979x |
| pilot card-instruct/B | 4 | 2.7733 | 20.35 | 1.926x |
| pilot card-instruct/C | 4 | 2.8414 | 20.85 | 1.973x |
| pilot greedy/G | 4 | 2.8467 | 20.89 | 1.977x |
| pilot mesh-default/A | 4 | 2.6649 | 19.56 | 1.851x |
| pilot mesh-default/B | 4 | 2.4564 | 18.03 | 1.706x |
| pilot mesh-default/C | 4 | 2.6448 | 19.41 | 1.837x |
| pilot thinking/A | 4 | 2.5878 | 18.99 | 1.797x |
| pilot thinking/B | 3 | 2.2402 | 17.63 | 1.668x |
| pilot thinking/C | 4 | 2.6313 | 19.31 | 1.827x |
| stock card-instruct/A | 4 | 2.8171 | 20.67 | 1.956x |
| stock card-instruct/B | 4 | 2.709 | 19.88 | 1.881x |
| stock card-instruct/C | 4 | 2.781 | 20.41 | 1.931x |
| stock greedy/G | 4 | 2.8032 | 20.57 | 1.947x |
| stock mesh-default/A | 4 | 2.631 | 19.31 | 1.827x |
| stock mesh-default/B | 3 | 2.2138 | 17.42 | 1.649x |
| stock mesh-default/C | 4 | 2.5523 | 18.73 | 1.772x |
| stock thinking/A | 4 | 2.4446 | 17.94 | 1.698x |
| stock thinking/B | 2 | 1.8991 | 16.53 | 1.564x |
| stock thinking/C | 3 | 2.2484 | 17.69 | 1.674x |

## What the run cost (rented time, disk and traffic not included)

| role | instance | GPU | price | rented | cost |
|---|---|---|---|---|---|
| teacher | 62748070 | 4 x L40S | $1.94/h | 8.2 h | $15.91 |
| mesh-1 | 62757615 | 1 x Tesla V100S | $0.22/h | 1.0 h | $0.22 |
| mesh-2 | 62757617 | 1 x Tesla V100S | $0.22/h | 1.0 h | $0.22 |
| mesh-3 | 62757621 | 1 x Tesla V100S | $0.22/h | 1.0 h | $0.22 |
| mesh-4 | 62757623 | 1 x Tesla V100 | $0.34/h | 1.0 h | $0.35 |
| trainer | 62795237 | 1 x RTX PRO 4500 | $0.38/h | 5.6 h | $2.13 |

Total: $19.06
