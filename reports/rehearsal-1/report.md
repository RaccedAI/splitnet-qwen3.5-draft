# Draft against no draft: run rehearsal-1

Built 2026-11-26 11:12 from runs/rehearsal-1.

## Summary

|  | Tokens per pass, gamma = 4 (G greedy, A, C default) | llama.cpp tokens/s (greedy, default) | Projected mesh tokens/s (G, A) |
|---|---|---|---|
| none | 1 | 145.29, 143.77 | 95.9 |
| pilot | 3.04, 2.69, 2.82 | - | 68.16 (gamma 1), 65.52 (gamma 1) |
| stock | 3.07, 2.71, 2.84 | 40.75, 37.72 (stock-n1) | 68.34 (gamma 1), 65.66 (gamma 1) |
| ngram | not applicable | 136.41, 137.46 | not applicable |

## Tokens per pass by draft length (eval, 95% intervals)

Profile greedy, rule G:

| gamma | pilot | stock |
|---|---|---|
| 1 | 1.76 [1.74, 1.77] | 1.76 [1.74, 1.78] |
| 2 | 2.32 [2.28, 2.36] | 2.33 [2.29, 2.38] |
| 3 | 2.73 [2.67, 2.81] | 2.76 [2.69, 2.83] |
| 4 | 3.04 [2.95, 3.14] | 3.07 [2.98, 3.18] |
| 5 | 3.27 [3.15, 3.40] | 3.31 [3.20, 3.45] |
| 6 | 3.45 [3.31, 3.60] | 3.50 [3.36, 3.66] |
| 8 | 3.70 [3.53, 3.90] | 3.77 [3.60, 3.97] |
| 12 | 3.96 [3.75, 4.21] | 4.04 [3.82, 4.29] |
| 16 | 4.09 [3.86, 4.38] | 4.18 [3.94, 4.47] |

Profile mesh-default, rule A:

| gamma | pilot | stock |
|---|---|---|
| 1 | 1.69 [1.67, 1.71] | 1.69 [1.67, 1.71] |
| 2 | 2.15 [2.11, 2.20] | 2.16 [2.12, 2.21] |
| 3 | 2.47 [2.40, 2.55] | 2.49 [2.41, 2.57] |
| 4 | 2.69 [2.59, 2.80] | 2.71 [2.62, 2.82] |
| 5 | 2.85 [2.73, 2.97] | 2.87 [2.75, 3.00] |
| 6 | 2.96 [2.82, 3.11] | 2.99 [2.86, 3.14] |
| 8 | 3.12 [2.95, 3.29] | 3.15 [2.99, 3.33] |
| 12 | 3.27 [3.08, 3.48] | 3.31 [3.12, 3.52] |
| 16 | 3.34 [3.13, 3.57] | 3.38 [3.17, 3.61] |

Profile mesh-default, rule C:

| gamma | pilot | stock |
|---|---|---|
| 1 | 1.71 [1.69, 1.73] | 1.72 [1.70, 1.73] |
| 2 | 2.22 [2.17, 2.26] | 2.22 [2.18, 2.27] |
| 3 | 2.57 [2.50, 2.64] | 2.58 [2.51, 2.65] |
| 4 | 2.82 [2.73, 2.92] | 2.84 [2.75, 2.94] |
| 5 | 3.00 [2.89, 3.13] | 3.03 [2.91, 3.14] |
| 6 | 3.14 [3.01, 3.28] | 3.16 [3.03, 3.30] |
| 8 | 3.32 [3.16, 3.49] | 3.35 [3.19, 3.52] |
| 12 | 3.50 [3.31, 3.71] | 3.54 [3.35, 3.74] |
| 16 | 3.58 [3.38, 3.82] | 3.62 [3.41, 3.85] |

## Accepted share by position in the draft (eval, gamma = 4)

| arm | profile/rule | position 1 | position 2 | position 3 | position 4 |
|---|---|---|---|---|---|
| pilot | greedy/G | 0.7219 | 0.7527 | 0.7909 | 0.815 |
| pilot | mesh-default/A | 0.6404 | 0.7 | 0.7529 | 0.7951 |
| pilot | mesh-default/C | 0.6731 | 0.723 | 0.7599 | 0.7972 |
| stock | greedy/G | 0.7268 | 0.7588 | 0.7935 | 0.8215 |
| stock | mesh-default/A | 0.6459 | 0.7043 | 0.7546 | 0.7984 |
| stock | mesh-default/C | 0.6772 | 0.7261 | 0.7617 | 0.7985 |

## By source and profile (tau(4), rule G on greedy, else A)

| split | source | profile | pilot | stock |
|---|---|---|---|---|
| eval | aya | card-instruct | 2.75 [2.43, 3.14] | 2.86 [2.61, 3.16] |
| eval | aya | greedy | 3.20 [2.82, 3.56] | 3.24 [2.86, 3.58] |
| eval | aya | mesh-default | 2.46 [2.27, 2.70] | 2.49 [2.30, 2.72] |
| eval | aya | thinking | 2.69 [2.57, 2.80] | 2.69 [2.57, 2.81] |
| eval | dolly | card-instruct | 2.54 [2.38, 2.82] | 2.55 [2.38, 2.84] |
| eval | dolly | greedy | 2.78 [2.57, 3.05] | 2.81 [2.59, 3.07] |
| eval | dolly | mesh-default | 2.41 [2.29, 2.56] | 2.41 [2.30, 2.55] |
| eval | dolly | thinking | 2.67 [2.53, 2.89] | 2.68 [2.55, 2.90] |
| eval | gsm8k | card-instruct | 3.92 [3.73, 4.15] | 3.89 [3.73, 4.11] |
| eval | gsm8k | greedy | 3.92 [3.71, 4.10] | 3.96 [3.77, 4.12] |
| eval | gsm8k | mesh-default | 3.70 [3.53, 3.88] | 3.72 [3.54, 3.91] |
| eval | gsm8k | thinking | 3.43 [3.17, 3.69] | 3.46 [3.18, 3.73] |
| eval | magicoder | card-instruct | 3.51 [3.36, 3.69] | 3.54 [3.39, 3.73] |
| eval | magicoder | greedy | 3.57 [3.48, 3.67] | 3.61 [3.51, 3.71] |
| eval | magicoder | mesh-default | 3.23 [3.13, 3.34] | 3.25 [3.15, 3.36] |
| eval | magicoder | thinking | 3.22 [3.08, 3.40] | 3.23 [3.08, 3.41] |
| eval | oasst2 | card-instruct | 2.50 [2.38, 2.60] | 2.53 [2.40, 2.65] |
| eval | oasst2 | greedy | 2.56 [2.48, 2.66] | 2.58 [2.50, 2.68] |
| eval | oasst2 | mesh-default | 2.25 [2.13, 2.37] | 2.26 [2.15, 2.38] |
| eval | oasst2 | thinking | 2.58 [2.47, 2.71] | 2.58 [2.48, 2.69] |
| eval | ultrachat | card-instruct | 2.54 [2.33, 2.85] | 2.59 [2.37, 2.91] |
| eval | ultrachat | greedy | 2.68 [2.55, 2.81] | 2.70 [2.58, 2.83] |
| eval | ultrachat | mesh-default | 2.23 [2.14, 2.34] | 2.26 [2.17, 2.37] |
| eval | ultrachat | thinking | 2.76 [2.57, 2.99] | 2.77 [2.57, 3.00] |
| transfer | cnn_dailymail | card-instruct | 2.73 [2.63, 2.83] | 2.76 [2.67, 2.87] |
| transfer | cnn_dailymail | greedy | 2.79 [2.73, 2.85] | 2.81 [2.75, 2.87] |
| transfer | cnn_dailymail | mesh-default | 2.50 [2.44, 2.56] | 2.51 [2.45, 2.57] |
| transfer | cnn_dailymail | thinking | 2.85 [2.79, 2.91] | 2.85 [2.80, 2.91] |

## eval against transfer (tau(4))

| arm | profile/rule | eval | transfer |
|---|---|---|---|
| pilot | greedy/G | 3.04 [2.95, 3.14] | 2.79 [2.73, 2.85] |
| pilot | mesh-default/A | 2.69 [2.59, 2.80] | 2.50 [2.44, 2.56] |
| pilot | mesh-default/C | 2.82 [2.73, 2.92] | 2.62 [2.57, 2.68] |
| stock | greedy/G | 3.07 [2.98, 3.18] | 2.81 [2.75, 2.87] |
| stock | mesh-default/A | 2.71 [2.62, 2.82] | 2.51 [2.45, 2.57] |
| stock | mesh-default/C | 2.84 [2.75, 2.94] | 2.64 [2.58, 2.69] |

## Sweep and learning curve

Best: {'run': 'mix', 'loss': 'mix', 'lr': 2e-05, 'score': 2.889393851242357, 'checkpoint': 'mix/ckpt-000010'}

| run | loss | lr | primary score |
|---|---|---|---|
| mix | {"w_kl": 0.5, "w_tv": 0.5, "w_ce": 0.0} | 2e-05 | 2.8894 |
| mix-lr5e-05 | {"w_kl": 0.5, "w_tv": 0.5, "w_ce": 0.0} | 5e-05 | 2.7912 |

| share of pilot | tokens | primary score |
|---|---|---|
| 0.5 | 167891 | 2.8854 |
| 1.0 | 330479 | 2.8894 |

Gain per doubling: [0.0014]; suggested full size: 330479 tokens.

## Quantisation check

| file | same top token as bf16 (%) | mean KLD |
|---|---|---|
| Q8_0 | 98.581 | 0.001026 |
| Q4_K_M | 89.991 | 0.05316 |

Token table equals the target's: True. G4 quantisation: False.

## Level 2: llama.cpp on one machine

Accepted share predicted by replay comes from the none configuration's own requests (rollouts/bench).

| configuration | tokens/s greedy | tokens/s default | accepted share (server) | predicted by replay (G, A) | greedy texts unlike none's |
|---|---|---|---|---|---|
| ngram | 136.41 | 137.46 | 0.277 |  | 3/40 |
| none | 145.29 | 143.77 |  |  |  |
| stock-n1 | 40.75 | 37.72 | 0.715 | 0.734, 0.687 | 0/40 |
| stock-n2 | 43.37 | 34.6 | 0.611 | 0.638, 0.572 | 25/40 |
| stock-n3 | 38.31 | 34.42 | 0.534 | 0.555, 0.486 | 30/40 |
| stock-n4 | 38.21 | 36.27 | 0.468 | 0.485, 0.416 | 25/40 |
| stock-n8 | 37.75 | 35.33 | 0.306 | 0.315, 0.260 | 24/40 |
| tuned-n3 | 39.23 | 37.18 | 0.517 | 0.543, 0.473 | 27/40 |
| tuned-q8-n3 | 39.62 | 36.41 | 0.538 |  | 26/40 |

## Level 3: projection onto the ring

No draft: 95.9 tokens/s. Draft step 9.595 ms, rollback 0.0 ms (assumed), the head's output layer 2.869 ms a row. G3 (b): 0.697x, fails.

| arm, profile/rule | best gamma | tokens per pass | tokens/s | against no draft |
|---|---|---|---|---|
| pilot card-instruct/A | 1 | 1.7436 | 67.68 | 0.706x |
| pilot card-instruct/B | 1 | 1.7228 | 66.87 | 0.697x |
| pilot card-instruct/C | 1 | 1.7463 | 67.78 | 0.707x |
| pilot greedy/G | 1 | 1.7561 | 68.16 | 0.711x |
| pilot mesh-default/A | 1 | 1.688 | 65.52 | 0.683x |
| pilot mesh-default/B | 1 | 1.6442 | 63.82 | 0.665x |
| pilot mesh-default/C | 1 | 1.7123 | 66.46 | 0.693x |
| pilot thinking/A | 1 | 1.7331 | 67.27 | 0.701x |
| pilot thinking/B | 1 | 1.7045 | 66.16 | 0.69x |
| pilot thinking/C | 1 | 1.776 | 68.93 | 0.719x |
| stock card-instruct/A | 1 | 1.7502 | 67.93 | 0.708x |
| stock card-instruct/B | 1 | 1.7265 | 67.01 | 0.699x |
| stock card-instruct/C | 1 | 1.7519 | 68.0 | 0.709x |
| stock greedy/G | 1 | 1.7607 | 68.34 | 0.713x |
| stock mesh-default/A | 1 | 1.6917 | 65.66 | 0.685x |
| stock mesh-default/B | 1 | 1.6449 | 63.84 | 0.666x |
| stock mesh-default/C | 1 | 1.7158 | 66.6 | 0.694x |
| stock thinking/A | 1 | 1.7355 | 67.36 | 0.702x |
| stock thinking/B | 1 | 1.6985 | 65.93 | 0.687x |
| stock thinking/C | 1 | 1.7735 | 68.84 | 0.718x |

## What the run cost (rented time, disk and traffic not included)

| role | instance | GPU | price | rented | cost |
|---|---|---|---|---|---|
| rehearsal | 62656509 | 1 x RTX A6000 | $0.58/h | 2.6 h | $1.52 |

Total: $1.52
