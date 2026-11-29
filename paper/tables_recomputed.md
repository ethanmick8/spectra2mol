
### table1_comparison

| row | ibm_top1 | ibm_top5 | ibm_top10 | nist_top1 | nist_top5 | nist_top10 |
|---|---|---|---|---|---|---|
| Alberts 2024 (spectrum only) | 20.3 | 39.6 | 45.9 | 19.1 | 36.9 | 43.3 |
| Alberts 2025, their protocol | 37.0±0.8 | 54.1 | 55.4 | 29.0±0.9 | 48.0 | 48.9 |
| Alberts 2025, our protocol | 37.8±0.4 | 59.2 | 65.7 | 32.4±3.0 | 52.8 | 54.8 |
| Ours, no encoder layer fusion | 40.2±0.4 | 63.6 | 70.6 | 41.6±2.8 | 61.5 | 62.1 |
| Ours, full | 38.0±0.4 | 61.3 | 68.5 | 43.0±1.6 | 65.6 | 66.6 |
| Ours, full + re-ranking |  |  |  | — (paper 47.1) | — (paper 65.9) | — (paper 66.6) |
| Alberts 2024 + formula | 35.9 | 62.4 | 69.2 | 32.2 | 66.5 | 70.4 |
| Ours, full + formula | 51.3±1.2 | 75.6 | 81.5 | 61.2±0.4 | 83.8 | 84.7 |

### table2_components

| row | ibm_top1 | ibm_top5 | ibm_top10 | nist_top1 | nist_top5 | nist_top10 |
|---|---|---|---|---|---|---|
| Full model (lambda = 0.1) | 38.0±0.4 | 61.3 | 68.5 | 43.0±1.6 | 65.6 | 66.6 |
| lambda = 1 | 33.6±0.2 | 56.7 | 64.3 | 43.9±1.3 | 68.2 | 69.9 |
| lambda = 0 | 38.5±0.3 | 61.6 | 68.7 | 43.1±1.8 | 64.8 | 65.7 |
| - encoder layer fusion | 40.2±0.4 | 63.6 | 70.6 | 41.6±2.8 | 61.5 | 62.1 |
| - fMoE (dense FFN decoder), lambda = 1 | 33.4±1.9 | 56.8 | 64.3 | 43.0±3.5 | 65.8 | 67.5 |
| - SMILES augmentation, lambda = 1 |  |  |  | 27.7±2.1 | 51.4 | 60.5 |
| - IBM-MD pretraining, lambda = 1 |  |  |  | 29.0±1.7 | 51.0 | 52.4 |

### table3_fusion

| row | ibm_top1 | ibm_top5 | ibm_top10 | nist_top1 | nist_top5 | nist_top10 |
|---|---|---|---|---|---|---|
| lambda = 1, none | 30.3±2.7 | 53.9 | 61.9 | 35.5±4.9 | 61.5 | 62.6 |
| lambda = 1, uniform mean | 33.6±2.1 | 56.9 | 64.4 | 41.8±1.1 | 66.8 | 67.4 |
| lambda = 1, gate LCS | 34.0±2.2 | 57.2 | 64.8 | 42.2±4.3 | 66.4 | 68.2 |
| lambda = 1, Choquet (id), lambda_I = 0.01 | 33.6±0.2 | 56.7 | 64.3 | 43.9±1.3 | 68.2 | 69.9 |
| lambda = 1, Choquet (id), lambda_I = 0 | 33.2±0.7 | 56.3 | 63.9 | 45.4±2.1 | 67.7 | 68.7 |
| lambda = 0.1, none | 40.2±0.4 | 63.6 | 70.6 | 41.6±2.8 | 61.5 | 62.1 |
| lambda = 0.1, Choquet (id) | 38.0±0.4 | 61.3 | 68.5 | 43.0±1.6 | 65.6 | 66.6 |
| lambda = 0, none | 40.6±0.1 | 64.1 | 71.0 | 40.8±2.4 ~ (paper 40.9) | 61.9 | 62.6 |
| lambda = 0, Choquet (id) | 38.5±0.3 | 61.6 | 68.7 | 43.1±1.8 | 64.8 | 65.7 |
| lambda = 0, no fMoE, none | 40.0±0.6 | 63.4 | 70.5 | 40.5±1.3 | 62.2 | 63.2 |
| lambda = 0, no fMoE, Choquet (id) | 38.9±0.6 | 61.8 | 69.0 | 43.3±1.3 ~ (paper 43.2) | 63.9 | 65.5 |

### table4_similarity

| row | nist_top1 | nist_top5 | nist_top10 |
|---|---|---|---|
| Alberts 2024 | 19.1 | 36.9 | 43.3 |
| Alberts 2025 | 29.0±0.9 | 48.0 | 48.9 |
| Ours, baseline | 37.5±4.5 | 63.7 | 64.9 |
| Ours, full | 43.0±1.6 | 65.6 | 66.6 |
| Alberts 2024 + formula | 32.2 | 66.5 | 70.4 |
| Ours, baseline + formula | 61.9±1.6 | 82.0 | 82.3 |
| Ours, full + formula | 61.2±0.4 | 83.8 | 84.7 |

### esi_scaffold

| row | nist_top1 | nist_top5 | nist_top10 |
|---|---|---|---|
| Ours, full (lambda = 1) | 0.3±0.3 | 2.2 | 2.3 |
| Ours, baseline (lambda = 1) | 0.9±0.3 | 1.7 | 2.1 |
| Alberts 2025, their protocol | 0.0 | 0.5 | 1.0 |

### esi_position_encoding

| row | ibm_top1 | ibm_top5 | ibm_top10 |
|---|---|---|---|
| RoPE (plain backbone) | 40.0±0.6 | 63.4 | 70.5 |
| learned absolute positions | 34.6±2.5 | 58.0 | 65.4 |

### esi_depth_screen

| row | ibm_top1 | ibm_top5 | ibm_top10 |
|---|---|---|---|
| 6 layers, none | 5.3±0.2 | 14.4 | 19.1 |
| 6 layers, induced LOSN | 6.0±0.3 | 15.7 | 20.8 ~ (paper 20.7) |
| 6 layers, Choquet (id) | 6.3±0.1 | 16.2 | 21.3 |
| 8 layers, none | 5.1±0.3 | 13.9 ~ (paper 13.8) | 19.1 ~ (paper 19.0) |
| 8 layers, induced LOSN | 6.2±0.8 | 14.8 | 19.8 |
| 8 layers, Choquet (id) | 6.1±0.4 | 15.5 | 20.8 |

### esi_decoder_screen

| row | nist_top1 | nist_top5 | nist_top10 |
|---|---|---|---|
| Dense FFN | 14.3±1.8 | 38.8 | 48.6 |
| Unweighted sum | 21.9±1.3 | 46.6 ~ (paper 46.7) | 53.3 |
| Induced LOSN | 16.3±3.9 ~ (paper 16.4) | 41.7 | 49.7 |
| Induced LOSN, gate-scaled | 14.9±1.3 | 36.7 | 46.6 ~ (paper 46.7) |
| ELOS | 13.7±4.8 | 35.7 | 46.5 |
| Choquet, rank slots | 17.4±5.7 ~ (paper 17.5) | 40.3 | 49.0 |
| Choquet, identity-indexed | 18.6±2.4 | 45.5 | 52.9 |
| LCS (router softmax) | 14.3±1.8 ~ (paper 14.2) | 40.0 | 49.7 |

### esi_nist_screens

| row | nist_top1 | nist_top5 | nist_top10 |
|---|---|---|---|
| PE: RoPE, patch 75 | 28.1±0.9 | 55.6 | 61.6 |
| PE: learned absolute | 14.1±3.6 | 43.0 | 52.7 |
| PE: sinusoidal | 11.2±8.2 | 27.8 | 33.6 |
| PE: RoPE, patch 150 | 27.8±0.7 ~ (paper 27.9) | 52.2 | 58.9 |
| PE: RoPE, patch 25 | 24.2±7.6 | 48.2 | 55.0 |
| lambda = 0: fMoE + fusion | 31.8±2.2 | 56.3 | 63.5 |
| lambda = 0: fMoE, no fusion | 28.9±2.7 | 52.7 | 59.0 |
| lambda = 0: dense + fusion | 33.7±2.1 | 57.0 | 63.1 |
| lambda = 0: dense, no fusion | 28.1±0.9 | 55.6 | 61.6 |

### esi_augmentation

| row | nist_top1 | nist_top5 | nist_top10 |
|---|---|---|---|
| Full (lambda = 1), our augmentation | 43.9±1.3 | 68.2 | 69.9 |
| Full, their fine-tuning augmentation | 38.7±2.5 | 65.4 | 73.7 |
| Full, their pretraining + fine-tuning augmentation | 37.3±2.3 | 67.1 | 74.0 |
| Full, their pretraining, our fine-tuning augmentation | 38.1±10.4 | 64.9 | 71.0 |

11 cells differ from the published value by 0.1 (~), just rounding conventions.
