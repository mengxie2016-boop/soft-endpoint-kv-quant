# v2 Run 3 - confirmation and paper completeness: Qwen/Qwen2.5-7B-Instruct + Qwen/Qwen2.5-3B-Instruct (torch.float16), 2-bit KIVI-layout KV cache (G=128)

- Platform: Kaggle GPU T4 x2; status: complete; elapsed 11700 s
- Harness identical to v2 Run 1 / Run 2 (KIVI per-channel K / per-token V min-max normalization to [-1, 1], G=128, 2.25 bits/elem; calibration on WikiText-2 train 4 x 2048; WikiText-2 test 32 x 2048; LongBench selection / prompts / chat template / official scoring; paired bootstrap 10,000 resamples, seed 2026).
- Parts completed: part1, part2, part4, part3

## Parity checks vs v2 Run 2 / Run 1

- 7B_calibration_codebooks_vs_run2: {"EP2_K": true, "EP2_V": true, "AEP2_K": true, "AEP2_V": true, "Soft76_K": true, "Soft76_V": true, "Soft82_K": true, "Soft82_V": true, "Soft88_K": true, "Soft88_V": true, "Soft92_K": true, "Soft92_V": true}
- 7B_fp16_ppl_vs_run1: {"run3": 7.330909687670672, "run1": 7.330909687670672, "identical": true}
- 7B_ppl_R128_C6_K76_V92_vs_run2: {"run3": 8.042110703239228, "run2": 8.042110703239228, "identical": true}
- 7B_ppl_R0_C6_K76_V92_vs_run2: {"run3": 10.26787351117282, "run2": 10.26787351117282, "identical": true}

## Calibrated codebooks - Qwen2.5-7B-Instruct (normalized z-domain)

| codebook | K levels | K c/e | K zMSE | K tailMSE(rho=3) | V levels | V c/e | V zMSE | V tailMSE(rho=3) |
|---|---|---|---|---|---|---|---|---|
| KIVI | [-1.0, -0.333333, 0.333333, 1.0] | - | 0.03703 | 0.03662 | [-1.0, -0.333333, 0.333333, 1.0] | - | 0.03658 | 0.03561 |
| EP2 | [-1.0, -0.27, 0.27, 1.0] | c=0.270 | 0.03414 | 0.03820 | [-1.0, -0.25, 0.25, 1.0] | c=0.250 | 0.03154 | 0.03644 |
| LM | [-0.633325, -0.192987, 0.191837, 0.631501] | - | 0.01856 | 0.02458 | [-0.602527, -0.187107, 0.170922, 0.590094] | - | 0.01744 | 0.02478 |
| AEP2 | [-0.721058, -0.236839, 0.245926, 0.727066] | - | 0.02041 | 0.02198 | [-0.703765, -0.232652, 0.218769, 0.702026] | - | 0.01933 | 0.02191 |
| Soft72 | [-0.72, -0.24, 0.24, 0.72] | c=0.240, e=0.72 | 0.02028 | 0.02199 | [-0.72, -0.23, 0.23, 0.72] | c=0.230, e=0.72 | 0.01985 | 0.02198 |
| Soft76 | [-0.76, -0.253, 0.253, 0.76] | c=0.253, e=0.76 | 0.02175 | 0.02232 | [-0.76, -0.241, 0.241, 0.76] | c=0.241, e=0.76 | 0.02130 | 0.02259 |
| Soft80 | [-0.8, -0.265, 0.265, 0.8] | c=0.265, e=0.80 | 0.02357 | 0.02342 | [-0.8, -0.252, 0.252, 0.8] | c=0.252, e=0.80 | 0.02300 | 0.02374 |
| Soft82 | [-0.82, -0.271, 0.271, 0.82] | c=0.271, e=0.82 | 0.02461 | 0.02422 | [-0.82, -0.257, 0.257, 0.82] | c=0.257, e=0.82 | 0.02390 | 0.02449 |
| Soft88 | [-0.88, -0.289, 0.289, 0.88] | c=0.289, e=0.88 | 0.02811 | 0.02747 | [-0.88, -0.272, 0.272, 0.88] | c=0.272, e=0.88 | 0.02683 | 0.02734 |
| Soft92 | [-0.92, -0.301, 0.301, 0.92] | c=0.301, e=0.92 | 0.03070 | 0.03019 | [-0.92, -0.282, 0.282, 0.92] | c=0.282, e=0.92 | 0.02892 | 0.02962 |
| Soft96 | [-0.96, -0.313, 0.313, 0.96] | c=0.313, e=0.96 | 0.03344 | 0.03325 | [-0.96, -0.291, 0.291, 0.96] | c=0.291, e=0.96 | 0.03104 | 0.03215 |

## Calibrated codebooks - Qwen2.5-3B-Instruct (normalized z-domain)

| codebook | K levels | K c/e | K zMSE | K tailMSE(rho=3) | V levels | V c/e | V zMSE | V tailMSE(rho=3) |
|---|---|---|---|---|---|---|---|---|
| KIVI | [-1.0, -0.333333, 0.333333, 1.0] | - | 0.03705 | 0.03673 | [-1.0, -0.333333, 0.333333, 1.0] | - | 0.03635 | 0.03550 |
| EP2 | [-1.0, -0.27, 0.27, 1.0] | c=0.270 | 0.03427 | 0.03840 | [-1.0, -0.26, 0.26, 1.0] | c=0.260 | 0.03169 | 0.03612 |
| LM | [-0.630248, -0.191112, 0.194076, 0.632563] | - | 0.01853 | 0.02453 | [-0.587814, -0.181053, 0.175385, 0.586795] | - | 0.01724 | 0.02473 |
| AEP2 | [-0.720977, -0.241824, 0.240233, 0.722286] | - | 0.02032 | 0.02194 | [-0.693436, -0.227297, 0.223907, 0.693892] | - | 0.01914 | 0.02185 |
| Soft76 | [-0.76, -0.253, 0.253, 0.76] | c=0.253, e=0.76 | 0.02175 | 0.02232 | [-0.76, -0.244, 0.244, 0.76] | c=0.244, e=0.76 | 0.02151 | 0.02274 |
| Soft82 | [-0.82, -0.272, 0.272, 0.82] | c=0.272, e=0.82 | 0.02467 | 0.02425 | [-0.82, -0.26, 0.26, 0.82] | c=0.260, e=0.82 | 0.02417 | 0.02476 |
| Soft88 | [-0.88, -0.291, 0.291, 0.88] | c=0.291, e=0.88 | 0.02822 | 0.02750 | [-0.88, -0.276, 0.276, 0.88] | c=0.276, e=0.88 | 0.02717 | 0.02763 |
| Soft92 | [-0.92, -0.302, 0.302, 0.92] | c=0.302, e=0.92 | 0.03076 | 0.03024 | [-0.92, -0.286, 0.286, 0.92] | c=0.286, e=0.92 | 0.02925 | 0.02987 |

## Part 1A - local endpoint neighborhood around C6 (0.76, 0.92), Qwen2.5-7B-Instruct, WikiText-2 test

- FP16 PPL: 7.3309

### R=128

| method | (e_K, e_V) | PPL | dNLL vs FP16 | dNLL vs C6 [95% CI] | CI excl. 0 |
|---|---|---|---|---|---|
| C6_K76_V92 | (0.76, 0.92) | 8.0421 | 0.09259 | 0.00000 [0.00000, 0.00000] | no |
| R3_K72_V92 | (0.72, 0.92) | 8.1403 | 0.10473 | 0.01214 [0.00943, 0.01474] | yes |
| R3_K80_V92 | (0.80, 0.92) | 7.9976 | 0.08704 | -0.00555 [-0.00843, -0.00265] | yes |
| R3_K76_V88 | (0.76, 0.88) | 8.0851 | 0.09792 | 0.00533 [0.00321, 0.00741] | yes |
| R3_K76_V96 | (0.76, 0.96) | 8.0304 | 0.09114 | -0.00145 [-0.00400, 0.00115] | no |

### R=0

| method | (e_K, e_V) | PPL | dNLL vs FP16 | dNLL vs C6 [95% CI] | CI excl. 0 |
|---|---|---|---|---|---|
| C6_K76_V92 | (0.76, 0.92) | 10.2679 | 0.33692 | 0.00000 [0.00000, 0.00000] | no |
| R3_K72_V92 | (0.72, 0.92) | 10.3450 | 0.34440 | 0.00748 [-0.00437, 0.01961] | no |
| R3_K80_V92 | (0.80, 0.92) | 10.3089 | 0.34091 | 0.00399 [-0.00570, 0.01409] | no |
| R3_K76_V88 | (0.76, 0.88) | 10.0700 | 0.31746 | -0.01946 [-0.03138, -0.00835] | yes |
| R3_K76_V96 | (0.76, 0.96) | 10.5642 | 0.36537 | 0.02845 [0.01872, 0.03902] | yes |

## Part 1B - residual-window sensitivity R in {0, 32, 64, 128}, Qwen2.5-7B-Instruct, WikiText-2 test

- Part 1B streams WikiText-2 in 32-token chunks (instead of 128) because with 128-token chunks the residual windows R=32 and R=64 produce exactly the same quantization schedule as R=128 (quantization is decided once per chunk and groups are G=128). All four R values are evaluated with the same fine-grained protocol; the 'chunk 128' columns are the Runs 1/2 protocol values for reference.
- FP16 PPL with chunk 32: 7.3312

| method | R=0 (chunk 32) | R=32 | R=64 | R=128 (chunk 32) | R=0 (chunk 128, Runs 1/2) | R=128 (chunk 128, Runs 1/2) |
|---|---|---|---|---|---|---|
| FP16 | 7.3312 | 7.3312 | 7.3312 | 7.3312 | 7.3309 | 7.3309 |
| KIVI-INT | 9.2152 | 8.3337 | 8.2175 | 8.0997 | 13.2620 | 8.3554 |
| EP2-MSE | 8.9455 | 8.1274 | 8.0121 | 7.9187 | 12.9013 | 8.1211 |
| AEP2-Both | 8.6671 | 8.2679 | 8.1654 | 8.0561 | 10.0409 | 8.2694 |
| C4_Soft82 | 8.4656 | 8.0243 | 7.9493 | 7.8798 | 9.9541 | 8.0104 |
| C5_Soft88 | 8.4534 | 7.9962 | 7.9155 | 7.8567 | 10.3243 | 7.9979 |
| C6_K76_V92 | 8.5821 | 8.0412 | 7.9746 | 7.8980 | 10.2679 | 8.0421 |

### Part 1B paired bootstrap over sequences: dNLL = NLL(method) - NLL(ref), negative = better

| R | method | vs | dNLL | 95% CI | CI excl. 0 |
|---|---|---|---|---|---|
| 0 | EP2-MSE | KIVI-INT | -0.02971 | [-0.03607, -0.02341] | yes |
| 0 | AEP2-Both | KIVI-INT | -0.06132 | [-0.07433, -0.04847] | yes |
| 0 | AEP2-Both | EP2-MSE | -0.03161 | [-0.04673, -0.01638] | yes |
| 0 | C4_Soft82 | KIVI-INT | -0.08485 | [-0.09624, -0.07283] | yes |
| 0 | C4_Soft82 | EP2-MSE | -0.05514 | [-0.06838, -0.04097] | yes |
| 0 | C4_Soft82 | AEP2-Both | -0.02352 | [-0.03036, -0.01658] | yes |
| 0 | C5_Soft88 | KIVI-INT | -0.08629 | [-0.09636, -0.07658] | yes |
| 0 | C5_Soft88 | EP2-MSE | -0.05658 | [-0.06727, -0.04576] | yes |
| 0 | C5_Soft88 | AEP2-Both | -0.02497 | [-0.03381, -0.01590] | yes |
| 0 | C5_Soft88 | C4_Soft82 | -0.00144 | [-0.00824, 0.00508] | no |
| 0 | C6_K76_V92 | KIVI-INT | -0.07118 | [-0.08128, -0.06142] | yes |
| 0 | C6_K76_V92 | EP2-MSE | -0.04147 | [-0.05371, -0.02984] | yes |
| 0 | C6_K76_V92 | AEP2-Both | -0.00986 | [-0.01927, -0.00030] | yes |
| 0 | C6_K76_V92 | C4_Soft82 | 0.01367 | [0.00628, 0.02083] | yes |
| 0 | C6_K76_V92 | C5_Soft88 | 0.01511 | [0.00923, 0.02125] | yes |
| 32 | EP2-MSE | KIVI-INT | -0.02506 | [-0.03163, -0.01902] | yes |
| 32 | AEP2-Both | KIVI-INT | -0.00793 | [-0.01818, 0.00261] | no |
| 32 | AEP2-Both | EP2-MSE | 0.01714 | [0.00711, 0.02767] | yes |
| 32 | C4_Soft82 | KIVI-INT | -0.03784 | [-0.04469, -0.03106] | yes |
| 32 | C4_Soft82 | EP2-MSE | -0.01277 | [-0.01935, -0.00648] | yes |
| 32 | C4_Soft82 | AEP2-Both | -0.02991 | [-0.03761, -0.02234] | yes |
| 32 | C5_Soft88 | KIVI-INT | -0.04134 | [-0.04858, -0.03439] | yes |
| 32 | C5_Soft88 | EP2-MSE | -0.01628 | [-0.02173, -0.01096] | yes |
| 32 | C5_Soft88 | AEP2-Both | -0.03342 | [-0.04337, -0.02367] | yes |
| 32 | C5_Soft88 | C4_Soft82 | -0.00351 | [-0.00734, 0.00022] | no |
| 32 | C6_K76_V92 | KIVI-INT | -0.03574 | [-0.04174, -0.02976] | yes |
| 32 | C6_K76_V92 | EP2-MSE | -0.01067 | [-0.01671, -0.00467] | yes |
| 32 | C6_K76_V92 | AEP2-Both | -0.02781 | [-0.03512, -0.02066] | yes |
| 32 | C6_K76_V92 | C4_Soft82 | 0.00210 | [-0.00205, 0.00625] | no |
| 32 | C6_K76_V92 | C5_Soft88 | 0.00560 | [0.00028, 0.01084] | yes |
| 64 | EP2-MSE | KIVI-INT | -0.02531 | [-0.03094, -0.01979] | yes |
| 64 | AEP2-Both | KIVI-INT | -0.00637 | [-0.01526, 0.00308] | no |
| 64 | AEP2-Both | EP2-MSE | 0.01895 | [0.01018, 0.02813] | yes |
| 64 | C4_Soft82 | KIVI-INT | -0.03319 | [-0.03908, -0.02703] | yes |
| 64 | C4_Soft82 | EP2-MSE | -0.00787 | [-0.01403, -0.00158] | yes |
| 64 | C4_Soft82 | AEP2-Both | -0.02682 | [-0.03326, -0.02084] | yes |
| 64 | C5_Soft88 | KIVI-INT | -0.03744 | [-0.04305, -0.03203] | yes |
| 64 | C5_Soft88 | EP2-MSE | -0.01213 | [-0.01701, -0.00732] | yes |
| 64 | C5_Soft88 | AEP2-Both | -0.03108 | [-0.03887, -0.02365] | yes |
| 64 | C5_Soft88 | C4_Soft82 | -0.00426 | [-0.00758, -0.00108] | yes |
| 64 | C6_K76_V92 | KIVI-INT | -0.03000 | [-0.03529, -0.02451] | yes |
| 64 | C6_K76_V92 | EP2-MSE | -0.00469 | [-0.01051, 0.00132] | no |
| 64 | C6_K76_V92 | AEP2-Both | -0.02364 | [-0.03024, -0.01723] | yes |
| 64 | C6_K76_V92 | C4_Soft82 | 0.00318 | [-0.00094, 0.00747] | no |
| 64 | C6_K76_V92 | C5_Soft88 | 0.00744 | [0.00286, 0.01239] | yes |
| 128 | EP2-MSE | KIVI-INT | -0.02260 | [-0.02791, -0.01768] | yes |
| 128 | AEP2-Both | KIVI-INT | -0.00540 | [-0.01291, 0.00277] | no |
| 128 | AEP2-Both | EP2-MSE | 0.01720 | [0.00927, 0.02551] | yes |
| 128 | C4_Soft82 | KIVI-INT | -0.02753 | [-0.03269, -0.02238] | yes |
| 128 | C4_Soft82 | EP2-MSE | -0.00493 | [-0.01092, 0.00132] | no |
| 128 | C4_Soft82 | AEP2-Both | -0.02213 | [-0.02861, -0.01603] | yes |
| 128 | C5_Soft88 | KIVI-INT | -0.03046 | [-0.03603, -0.02530] | yes |
| 128 | C5_Soft88 | EP2-MSE | -0.00786 | [-0.01270, -0.00287] | yes |
| 128 | C5_Soft88 | AEP2-Both | -0.02507 | [-0.03253, -0.01783] | yes |
| 128 | C5_Soft88 | C4_Soft82 | -0.00293 | [-0.00638, 0.00019] | no |
| 128 | C6_K76_V92 | KIVI-INT | -0.02522 | [-0.03016, -0.02008] | yes |
| 128 | C6_K76_V92 | EP2-MSE | -0.00262 | [-0.00848, 0.00348] | no |
| 128 | C6_K76_V92 | AEP2-Both | -0.01983 | [-0.02570, -0.01414] | yes |
| 128 | C6_K76_V92 | C4_Soft82 | 0.00231 | [-0.00067, 0.00543] | no |
| 128 | C6_K76_V92 | C5_Soft88 | 0.00524 | [0.00135, 0.00981] | yes |

## Part 2 - LongBench expansion, Qwen2.5-7B-Instruct, R=128

- lcc: file rows=500, qualifying (prompt >= 1024 tokens)=498; previous 40 = qualifying positions 0..39 (file idx 0..39); NEW 60 = qualifying positions 40..99 (file idx [40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 100]); ids of positions 0..39 match Runs 1/2: True; disjoint: True
- triviaqa: file rows=200, qualifying (prompt >= 1024 tokens)=200; previous 40 = qualifying positions 0..39 (file idx 0..39); NEW 60 = qualifying positions 40..99 (file idx [40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99]); ids of positions 0..39 match Runs 1/2: True; disjoint: True
- hotpotqa: file rows=200, qualifying (prompt >= 1024 tokens)=200; previous 40 = qualifying positions 0..39 (file idx 0..39); NEW 60 = qualifying positions 40..99 (file idx [40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99]); ids of positions 0..39 match Runs 1/2: True; disjoint: True

- 5-example lcc parity C6_K76_V92 vs Run 2: run3=[0.69, 1.0, 0.59, 0.59, 0.56] run2=[0.69, 1.0, 0.59, 0.59, 0.56] scores_identical=True preds_identical=True

### Scores - held-out NEW examples (qualifying positions 40..99, 60/task)

| method | lcc | triviaqa | hotpotqa | average |
|---|---|---|---|---|
| FP16 | 68.03 | 88.93 | 48.20 | 68.39 |
| KIVI-INT | 55.38 | 71.71 | 35.42 | 54.17 |
| EP2-MSE | 62.58 | 77.99 | 36.10 | 58.89 |
| C5_Soft88 | 55.45 | 75.49 | 46.14 | 59.03 |
| C6_K76_V92 | 55.45 | 79.05 | 38.85 | 57.78 |

| method | lcc n | <20% collapses | >=80% high-accuracy |
|---|---|---|---|
| FP16 | 60 | 5 | 25 |
| KIVI-INT | 60 | 8 | 12 |
| EP2-MSE | 60 | 8 | 19 |
| C5_Soft88 | 60 | 7 | 16 |
| C6_K76_V92 | 60 | 9 | 14 |

#### Paired bootstrap (10,000 resamples) - held-out NEW examples (qualifying positions 40..99, 60/task): score(method) - score(ref), positive = better

| task | method | vs | diff | 95% CI | n | CI excl. 0 |
|---|---|---|---|---|---|---|
| lcc | C6_K76_V92 | FP16 | -12.58 | [-21.25, -4.05] | 60 | yes |
| triviaqa | C6_K76_V92 | FP16 | -9.88 | [-18.31, -2.00] | 60 | yes |
| hotpotqa | C6_K76_V92 | FP16 | -9.35 | [-18.39, -0.61] | 60 | yes |
| ALL(pooled) | C6_K76_V92 | FP16 | -10.60 | [-15.70, -5.65] | 180 | yes |
| lcc | C6_K76_V92 | KIVI-INT | 0.07 | [-9.43, 9.67] | 60 | no |
| triviaqa | C6_K76_V92 | KIVI-INT | 7.33 | [-4.35, 19.14] | 60 | no |
| hotpotqa | C6_K76_V92 | KIVI-INT | 3.44 | [-4.80, 11.83] | 60 | no |
| ALL(pooled) | C6_K76_V92 | KIVI-INT | 3.61 | [-2.16, 9.56] | 180 | no |
| lcc | C6_K76_V92 | EP2-MSE | -7.13 | [-16.27, 1.80] | 60 | no |
| triviaqa | C6_K76_V92 | EP2-MSE | 1.05 | [-9.09, 11.37] | 60 | no |
| hotpotqa | C6_K76_V92 | EP2-MSE | 2.76 | [-6.55, 11.69] | 60 | no |
| ALL(pooled) | C6_K76_V92 | EP2-MSE | -1.11 | [-6.60, 4.41] | 180 | no |
| lcc | C6_K76_V92 | C5_Soft88 | 0.00 | [-9.43, 9.35] | 60 | no |
| triviaqa | C6_K76_V92 | C5_Soft88 | 3.56 | [-5.19, 12.56] | 60 | no |
| hotpotqa | C6_K76_V92 | C5_Soft88 | -7.28 | [-16.96, 1.96] | 60 | no |
| ALL(pooled) | C6_K76_V92 | C5_Soft88 | -1.24 | [-6.69, 4.26] | 180 | no |
| lcc | C5_Soft88 | FP16 | -12.58 | [-21.88, -3.23] | 60 | yes |
| triviaqa | C5_Soft88 | FP16 | -13.44 | [-22.33, -5.38] | 60 | yes |
| hotpotqa | C5_Soft88 | FP16 | -2.06 | [-10.46, 6.33] | 60 | no |
| ALL(pooled) | C5_Soft88 | FP16 | -9.36 | [-14.44, -4.16] | 180 | yes |
| lcc | C5_Soft88 | KIVI-INT | 0.07 | [-8.82, 8.93] | 60 | no |
| triviaqa | C5_Soft88 | KIVI-INT | 3.78 | [-7.34, 14.89] | 60 | no |
| hotpotqa | C5_Soft88 | KIVI-INT | 10.72 | [2.77, 19.55] | 60 | yes |
| ALL(pooled) | C5_Soft88 | KIVI-INT | 4.86 | [-0.78, 10.59] | 180 | no |
| lcc | C5_Soft88 | EP2-MSE | -7.13 | [-16.03, 1.68] | 60 | no |
| triviaqa | C5_Soft88 | EP2-MSE | -2.50 | [-12.58, 7.67] | 60 | no |
| hotpotqa | C5_Soft88 | EP2-MSE | 10.04 | [1.85, 19.05] | 60 | yes |
| ALL(pooled) | C5_Soft88 | EP2-MSE | 0.14 | [-5.23, 5.71] | 180 | no |

### Scores - full set (qualifying positions 0..99, 100/task, 300 pooled)

| method | lcc | triviaqa | hotpotqa | average |
|---|---|---|---|---|
| FP16 | 70.52 | 88.29 | 44.39 | 67.73 |
| KIVI-INT | 58.10 | 72.84 | 32.85 | 54.60 |
| EP2-MSE | 63.98 | 77.83 | 33.65 | 58.49 |
| C5_Soft88 | 59.27 | 79.20 | 40.48 | 59.65 |
| C6_K76_V92 | 59.05 | 80.45 | 37.62 | 59.04 |

| method | lcc n | <20% collapses | >=80% high-accuracy |
|---|---|---|---|
| FP16 | 100 | 9 | 45 |
| KIVI-INT | 100 | 13 | 24 |
| EP2-MSE | 100 | 13 | 38 |
| C5_Soft88 | 100 | 13 | 32 |
| C6_K76_V92 | 100 | 12 | 26 |

#### Paired bootstrap (10,000 resamples) - full set (qualifying positions 0..99, 100/task, 300 pooled): score(method) - score(ref), positive = better

| task | method | vs | diff | 95% CI | n | CI excl. 0 |
|---|---|---|---|---|---|---|
| lcc | C6_K76_V92 | FP16 | -11.47 | [-17.99, -5.23] | 100 | yes |
| triviaqa | C6_K76_V92 | FP16 | -7.84 | [-13.33, -2.80] | 100 | yes |
| hotpotqa | C6_K76_V92 | FP16 | -6.77 | [-14.41, 0.84] | 100 | no |
| ALL(pooled) | C6_K76_V92 | FP16 | -8.70 | [-12.52, -5.01] | 300 | yes |
| lcc | C6_K76_V92 | KIVI-INT | 0.95 | [-6.40, 8.33] | 100 | no |
| triviaqa | C6_K76_V92 | KIVI-INT | 7.60 | [-0.50, 15.63] | 100 | no |
| hotpotqa | C6_K76_V92 | KIVI-INT | 4.77 | [-2.53, 12.12] | 100 | no |
| ALL(pooled) | C6_K76_V92 | KIVI-INT | 4.44 | [0.10, 8.82] | 300 | yes |
| lcc | C6_K76_V92 | EP2-MSE | -4.93 | [-12.80, 2.58] | 100 | no |
| triviaqa | C6_K76_V92 | EP2-MSE | 2.62 | [-4.36, 9.71] | 100 | no |
| hotpotqa | C6_K76_V92 | EP2-MSE | 3.97 | [-3.22, 11.39] | 100 | no |
| ALL(pooled) | C6_K76_V92 | EP2-MSE | 0.55 | [-3.66, 4.86] | 300 | no |
| lcc | C6_K76_V92 | C5_Soft88 | -0.22 | [-7.50, 6.92] | 100 | no |
| triviaqa | C6_K76_V92 | C5_Soft88 | 1.25 | [-4.55, 7.13] | 100 | no |
| hotpotqa | C6_K76_V92 | C5_Soft88 | -2.86 | [-10.17, 4.47] | 100 | no |
| ALL(pooled) | C6_K76_V92 | C5_Soft88 | -0.61 | [-4.50, 3.34] | 300 | no |
| lcc | C5_Soft88 | FP16 | -11.25 | [-18.51, -4.00] | 100 | yes |
| triviaqa | C5_Soft88 | FP16 | -9.09 | [-14.86, -4.10] | 100 | yes |
| hotpotqa | C5_Soft88 | FP16 | -3.91 | [-10.92, 3.14] | 100 | no |
| ALL(pooled) | C5_Soft88 | FP16 | -8.09 | [-12.01, -4.34] | 300 | yes |
| lcc | C5_Soft88 | KIVI-INT | 1.17 | [-6.31, 8.95] | 100 | no |
| triviaqa | C5_Soft88 | KIVI-INT | 6.35 | [-1.21, 14.11] | 100 | no |
| hotpotqa | C5_Soft88 | KIVI-INT | 7.63 | [0.91, 14.22] | 100 | yes |
| ALL(pooled) | C5_Soft88 | KIVI-INT | 5.05 | [0.73, 9.26] | 300 | yes |
| lcc | C5_Soft88 | EP2-MSE | -4.71 | [-12.18, 2.76] | 100 | no |
| triviaqa | C5_Soft88 | EP2-MSE | 1.37 | [-5.54, 8.27] | 100 | no |
| hotpotqa | C5_Soft88 | EP2-MSE | 6.83 | [-0.39, 14.09] | 100 | no |
| ALL(pooled) | C5_Soft88 | EP2-MSE | 1.16 | [-3.12, 5.32] | 300 | no |

### Reference - previous examples (qualifying positions 0..39, Runs 1/2)

| method | lcc | triviaqa | hotpotqa | average |
|---|---|---|---|---|
| FP16 | 74.25 | 87.33 | 38.68 | 66.75 |
| KIVI-INT | 62.17 | 74.55 | 29.00 | 55.24 |
| EP2-MSE | 66.08 | 77.58 | 29.98 | 57.88 |
| C5_Soft88 | 65.00 | 84.75 | 31.99 | 60.58 |
| C6_K76_V92 | 64.45 | 82.55 | 35.76 | 60.92 |

## Part 4 - memory and latency microbenchmark (Qwen/Qwen2.5-7B-Instruct, prompt 2048 tokens + 128 generated, R=128, 3 warmup + 5 timed runs)

| method | prefill s | prefill tok/s | decode tok/s | peak alloc GB (sum GPUs) | peak reserved GB | KV cache total MB (theoretical) | quantized part MB | FP16 residual MB | scale/zero MB | codebook metadata B | compression vs FP16 | simulated cache tensor MB (stored dequantized) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FP16 | 1.792 | 1143.0 | 11.49 | 16.330 | 17.039 | 119.00 | 0.00 | 119.00 | 0.000 | 0 | 1.00x | 119.00 |
| KIVI-INT | 1.801 | 1137.4 | 11.49 | 16.330 | 17.039 | 22.75 | 14.00 | 7.00 | 1.750 | 32 | 5.23x | 119.00 |
| C5_Soft88 | 1.805 | 1134.7 | 11.49 | 16.330 | 17.039 | 22.75 | 14.00 | 7.00 | 1.750 | 32 | 5.23x | 119.00 |
| C6_K76_V92 | 1.807 | 1133.6 | 11.50 | 16.330 | 17.039 | 22.75 | 14.00 | 7.00 | 1.750 | 32 | 5.23x | 119.00 |

- The evaluation harness stores the KV cache dequantized (fake quantization), so measured peak VRAM and 'simulated cache tensor' reflect FP16 storage for every method; the KV-cache columns are the exact theoretical storage of a packed implementation (2-bit codes + FP16 min/max per group of 128 on the quantized part, FP16 residual window). Latency includes the simulation's quantize/dequantize overhead.

- Memory breakdown: {"FP16": {"cache_len": 2176, "quantized_tokens": 0, "bits_per_elem_quantized_part": null}, "KIVI-INT": {"cache_len": 2176, "quantized_tokens": 2048, "bits_per_elem_quantized_part": 2.25}, "C5_Soft88": {"cache_len": 2176, "quantized_tokens": 2048, "bits_per_elem_quantized_part": 2.25}, "C6_K76_V92": {"cache_len": 2176, "quantized_tokens": 2048, "bits_per_elem_quantized_part": 2.25}}

## Part 3 - cross-model generalization: Qwen/Qwen2.5-3B-Instruct (FP16), WikiText-2 test

- FP16 PPL: 8.5725

### R=128

| method | PPL | dNLL vs FP16 |
|---|---|---|
| FP16 | 8.5725 | 0.00000 |
| KIVI-INT | 11.0912 | 0.25760 |
| EP2-MSE | 10.6224 | 0.21441 |
| LloydMax-Asym | 11.8839 | 0.32663 |
| AEP2-Both | 10.2510 | 0.17882 |
| C4_Soft82 | 9.7289 | 0.12655 |
| C5_Soft88 | 9.8200 | 0.13586 |
| C6_K76_V92 | 9.8759 | 0.14154 |

### R=0

| method | PPL | dNLL vs FP16 |
|---|---|---|
| FP16 | 8.5725 | 0.00000 |
| KIVI-INT | 48.5429 | 1.73389 |
| EP2-MSE | 39.2796 | 1.52215 |
| LloydMax-Asym | 42.9211 | 1.61081 |
| AEP2-Both | 20.4071 | 0.86733 |
| C4_Soft82 | 17.8720 | 0.73468 |
| C5_Soft88 | 19.7383 | 0.83401 |
| C6_K76_V92 | 18.2072 | 0.75326 |

### Part 3 paired bootstrap over sequences: dNLL = NLL(method) - NLL(ref), negative = better

| R | method | vs | dNLL | 95% CI | CI excl. 0 |
|---|---|---|---|---|---|
| 128 | EP2-MSE | KIVI-INT | -0.04318 | [-0.05798, -0.02882] | yes |
| 128 | LloydMax-Asym | KIVI-INT | 0.06903 | [0.03143, 0.10283] | yes |
| 128 | LloydMax-Asym | EP2-MSE | 0.11222 | [0.07297, 0.14746] | yes |
| 128 | AEP2-Both | KIVI-INT | -0.07878 | [-0.11024, -0.05266] | yes |
| 128 | AEP2-Both | EP2-MSE | -0.03559 | [-0.06907, -0.00723] | yes |
| 128 | AEP2-Both | LloydMax-Asym | -0.14781 | [-0.16524, -0.13329] | yes |
| 128 | C4_Soft82 | KIVI-INT | -0.13105 | [-0.16049, -0.10657] | yes |
| 128 | C4_Soft82 | EP2-MSE | -0.08786 | [-0.11889, -0.06189] | yes |
| 128 | C4_Soft82 | LloydMax-Asym | -0.20008 | [-0.22054, -0.18251] | yes |
| 128 | C4_Soft82 | AEP2-Both | -0.05227 | [-0.05907, -0.04548] | yes |
| 128 | C5_Soft88 | KIVI-INT | -0.12173 | [-0.14590, -0.10141] | yes |
| 128 | C5_Soft88 | EP2-MSE | -0.07855 | [-0.10503, -0.05678] | yes |
| 128 | C5_Soft88 | LloydMax-Asym | -0.19076 | [-0.21302, -0.17051] | yes |
| 128 | C5_Soft88 | AEP2-Both | -0.04296 | [-0.05365, -0.03177] | yes |
| 128 | C5_Soft88 | C4_Soft82 | 0.00932 | [0.00259, 0.01664] | yes |
| 128 | C6_K76_V92 | KIVI-INT | -0.11606 | [-0.14672, -0.09125] | yes |
| 128 | C6_K76_V92 | EP2-MSE | -0.07287 | [-0.10481, -0.04651] | yes |
| 128 | C6_K76_V92 | LloydMax-Asym | -0.18509 | [-0.20463, -0.16864] | yes |
| 128 | C6_K76_V92 | AEP2-Both | -0.03728 | [-0.04279, -0.03171] | yes |
| 128 | C6_K76_V92 | C4_Soft82 | 0.01499 | [0.00869, 0.02174] | yes |
| 128 | C6_K76_V92 | C5_Soft88 | 0.00567 | [-0.00444, 0.01498] | no |
| 0 | EP2-MSE | KIVI-INT | -0.21174 | [-0.32839, -0.09231] | yes |
| 0 | LloydMax-Asym | KIVI-INT | -0.12308 | [-0.23044, -0.01256] | yes |
| 0 | LloydMax-Asym | EP2-MSE | 0.08866 | [-0.01265, 0.18916] | no |
| 0 | AEP2-Both | KIVI-INT | -0.86657 | [-0.96298, -0.76649] | yes |
| 0 | AEP2-Both | EP2-MSE | -0.65482 | [-0.75871, -0.55446] | yes |
| 0 | AEP2-Both | LloydMax-Asym | -0.74348 | [-0.81231, -0.67579] | yes |
| 0 | C4_Soft82 | KIVI-INT | -0.99921 | [-1.10129, -0.89415] | yes |
| 0 | C4_Soft82 | EP2-MSE | -0.78747 | [-0.89035, -0.68602] | yes |
| 0 | C4_Soft82 | LloydMax-Asym | -0.87613 | [-0.95127, -0.80085] | yes |
| 0 | C4_Soft82 | AEP2-Both | -0.13265 | [-0.17270, -0.09056] | yes |
| 0 | C5_Soft88 | KIVI-INT | -0.89989 | [-0.99490, -0.80365] | yes |
| 0 | C5_Soft88 | EP2-MSE | -0.68814 | [-0.79176, -0.58406] | yes |
| 0 | C5_Soft88 | LloydMax-Asym | -0.77680 | [-0.85287, -0.70242] | yes |
| 0 | C5_Soft88 | AEP2-Both | -0.03332 | [-0.07280, 0.00755] | no |
| 0 | C5_Soft88 | C4_Soft82 | 0.09933 | [0.04739, 0.15422] | yes |
| 0 | C6_K76_V92 | KIVI-INT | -0.98063 | [-1.06947, -0.88929] | yes |
| 0 | C6_K76_V92 | EP2-MSE | -0.76889 | [-0.85706, -0.68165] | yes |
| 0 | C6_K76_V92 | LloydMax-Asym | -0.85755 | [-0.92905, -0.78345] | yes |
| 0 | C6_K76_V92 | AEP2-Both | -0.11407 | [-0.14974, -0.07821] | yes |
| 0 | C6_K76_V92 | C4_Soft82 | 0.01858 | [-0.02480, 0.05915] | no |
| 0 | C6_K76_V92 | C5_Soft88 | -0.08075 | [-0.13202, -0.03175] | yes |

## Runtime

- 7B_load_calibration: 147 s
- part1A_neighborhood: 679 s
- part1B_residual_window: 4618 s
- part4_benchmark_7B: 416 s
- part3_3B: 781 s

## GPU memory

- {"cuda:0": {"max_allocated_GB": 11.606, "max_reserved_GB": 11.7}, "cuda:1": {"max_allocated_GB": 10.145, "max_reserved_GB": 10.169}}
