# Attribution ablation A1--A6

## Hypotheses and fixed definitions

[Protocol](PROTOCOL.md). Diagnostic only, explored validation, no GO gates and no test access.
No site/lambda rule is selected. Dense references have more real trainable parameters.
Factorial axes: objective x structure-handling x parent-input/sequential fitting.
Output cells share a GRAIL+projection penalty center; activation cells retain official zero-centered map ridge.
The operational objective axis therefore includes a different regularization space/center; it is not a pure unregularized-loss causal effect.

## Measurements

{"A5_expected": 72, "A5_replays": 72, "A6_endpoints": 24, "A6_expected": 24, "factorial_cells": 144, "factorial_expected": 144, "method_rule_selected": false, "parents": 6, "parents_expected": 6, "test_access": false, "updated_utc": "2026-11-30T22:51:46.259635+00:00"}

All accuracies below are percentages; means require all three parent seeds. CHECK error is pooled pre-BN consumer-output MSE.

### A1--A3: 2x2x2 table

| Dataset | Removed/site | Fit inputs | Activation: dense | Activation: +proj | Output: dense | Output: Hamilton |
|---|---:|---|---|---|---|---|
| cifar | 25% | parent retained | 64.17%; CE 0.9900; CHECK 0.2946; P 162562 | 42.07%; CE 1.6657; CHECK 0.7038; P 42034 | 71.73%; CE 0.8125; CHECK 0.1787; P 162562 | 64.10%; CE 1.0309; CHECK 0.3453; P 42034 |
| cifar | 25% | sequential | 69.80%; CE 0.8913; CHECK 0.2509; P 162562 | 61.50%; CE 1.1404; CHECK 0.7241; P 42034 | 71.53%; CE 0.8133; CHECK 0.1602; P 162562 | 68.10%; CE 0.9587; CHECK 0.3067; P 42034 |
| cifar | 50% | parent retained | 34.33%; CE 1.8165; CHECK 0.7482; P 72666 | 13.23%; CE 3.3135; CHECK 1.74; P 19098 | 54.73%; CE 1.2602; CHECK 0.4771; P 72666 | 31.37%; CE 1.8968; CHECK 0.8515; P 19098 |
| cifar | 50% | sequential | 54.07%; CE 1.3968; CHECK 0.6135; P 72666 | 39.60%; CE 1.8845; CHECK 1.69; P 19098 | 62.73%; CE 1.1225; CHECK 0.4032; P 72666 | 50.90%; CE 1.4853; CHECK 0.7275; P 19098 |
| cifar | 75% | parent retained | 10.53%; CE 2.5630; CHECK 1.387; P 18482 | 10.27%; CE 2.5774; CHECK 2.223; P 5090 | 18.70%; CE 2.2445; CHECK 1.013; P 18482 | 12.80%; CE 2.4422; CHECK 1.514; P 5090 |
| cifar | 75% | sequential | 28.53%; CE 2.3275; CHECK 1.173; P 18482 | 25.83%; CE 2.2117; CHECK 2.289; P 5090 | 41.77%; CE 1.7877; CHECK 0.8295; P 18482 | 26.57%; CE 2.2716; CHECK 1.318; P 5090 |
| eurosat | 25% | parent retained | 91.37%; CE 0.2452; CHECK 0.1965; P 162562 | 49.17%; CE 2.6239; CHECK 0.9902; P 42034 | 94.10%; CE 0.1626; CHECK 0.1162; P 162562 | 88.17%; CE 0.3084; CHECK 0.2922; P 42034 |
| eurosat | 25% | sequential | 95.10%; CE 0.1335; CHECK 0.1416; P 162562 | 92.23%; CE 0.2451; CHECK 0.959; P 42034 | 95.63%; CE 0.1189; CHECK 0.09249; P 162562 | 94.73%; CE 0.1529; CHECK 0.2258; P 42034 |
| eurosat | 50% | parent retained | 55.13%; CE 1.3878; CHECK 0.59; P 72666 | 18.77%; CE 4.6751; CHECK 1.647; P 19098 | 81.70%; CE 0.5215; CHECK 0.3554; P 72666 | 44.93%; CE 1.7131; CHECK 0.8294; P 19098 |
| eurosat | 50% | sequential | 90.70%; CE 0.2599; CHECK 0.393; P 72666 | 78.90%; CE 0.6321; CHECK 2.148; P 19098 | 93.00%; CE 0.1846; CHECK 0.2545; P 72666 | 87.93%; CE 0.3564; CHECK 0.5968; P 19098 |
| eurosat | 75% | parent retained | 23.87%; CE 4.0470; CHECK 1.184; P 18482 | 11.23%; CE 4.3037; CHECK 1.806; P 5090 | 37.03%; CE 2.7694; CHECK 0.8468; P 18482 | 17.20%; CE 4.2730; CHECK 1.562; P 5090 |
| eurosat | 75% | sequential | 73.07%; CE 0.9275; CHECK 0.8621; P 18482 | 54.83%; CE 1.4196; CHECK 2.727; P 5090 | 80.07%; CE 0.6511; CHECK 0.6106; P 18482 | 68.20%; CE 1.0820; CHECK 1.205; P 5090 |

[All seed/mean cells](A1_A3_factorial.csv), [per-site CHECK errors](A1_A3_CHECK_sites.csv).
[A4: uncompressed parents](A4_parents.csv).
[A5b: absolute accuracies/CE and augmentation/BN changes in pp](A5_BN_augmentation.csv).
[A5c: exact first-epoch initial/max loss and spike ratios](A5_loss_spikes.csv).
A5c denominator is iteration1, numerator is maximum over EVERY first-epoch iteration; means average per-seed ratios.
[A6: readout compensation removed, with fixed original references](A6_readout_ablation.csv).

## Interpretation and limitations

Report negative cells and interactions; the table is a comparison of specified regularized procedures.
Fixed-parent-input local errors and deployed compressed-prefix CHECK errors need not agree.
No validation-selected architecture, lambda, site policy, novelty or causal mechanism is claimed.
Any future method rule must use FIT/CHECK only and be proposed to the user before use.
Earlier studies used both official test datasets; this extension adds no test inference.

<!-- consolidated-numbers -->

## A4: parent validation numbers

| Dataset | Seed | Accuracy (%) | CE | Real parameters |
|---|---:|---:|---:|---:|
| cifar | 2026 | 78.30 | 0.625937 | 73898 |
| cifar | 2027 | 76.70 | 0.658996 | 73898 |
| cifar | 2028 | 78.80 | 0.628257 | 73898 |
| eurosat | 2026 | 96.50 | 0.099916 | 73898 |
| eurosat | 2027 | 96.50 | 0.099212 | 73898 |
| eurosat | 2028 | 97.00 | 0.094700 | 73898 |
| cifar | mean | 77.93 | 0.637730 | 73898 |
| eurosat | mean | 96.67 | 0.097943 | 73898 |

## A5b: zero-epoch changes under BN/augmentation

Three-seed means; pp denotes percentage points versus standard validation inference. Dropout remains disabled.
Joint BN+augmentation is provided separately from either intervention alone.

| Dataset | Removed/site | Method | Normal accuracy (%) | Augmentation change (pp) | Batch-stat BN change (pp) | Joint change (pp) |
|---|---:|---|---:|---:|---:|---:|
| cifar | 50% | C_direct | 50.90 | -6.13 | -6.40 | -8.27 |
| cifar | 50% | C_none | 11.17 | +0.00 | +8.63 | +9.17 |
| cifar | 50% | GRAIL+proj | 13.23 | -0.50 | +17.03 | +15.93 |
| cifar | 75% | C_direct | 26.57 | -4.70 | -7.97 | -9.90 |
| cifar | 75% | C_none | 10.97 | -0.33 | +0.07 | -0.97 |
| cifar | 75% | GRAIL+proj | 10.27 | -0.03 | +5.87 | +3.97 |
| eurosat | 50% | C_direct | 87.93 | -1.87 | -68.17 | -67.07 |
| eurosat | 50% | C_none | 12.20 | +0.30 | +0.23 | -0.30 |
| eurosat | 50% | GRAIL+proj | 18.77 | -0.47 | +0.03 | -0.87 |
| eurosat | 75% | C_direct | 68.20 | -5.07 | -53.80 | -53.20 |
| eurosat | 75% | C_none | 10.50 | +0.00 | -0.17 | +0.00 |
| eurosat | 75% | GRAIL+proj | 11.23 | +0.27 | -0.50 | -0.47 |

## A5c: first-epoch spike numbers

Initial loss is the first augmented training minibatch CE before its update. The maximum spans ALL first-epoch batches.
Ratios are computed per seed, then averaged. Mean(max/initial) generally differs from mean(max)/mean(initial).
Each replay matches the old first-epoch metrics and all previously sampled every10iteration losses exactly.

| Dataset | Removed/site | Method | Schedule horizon | Mean initial CE | Mean maximum CE | Mean spike ratio |
|---|---:|---|---:|---:|---:|---:|
| cifar | 50% | C_direct | 3 | 6.90591 | 8.55726 | 1.237 |
| cifar | 50% | C_direct | 30 | 6.90591 | 8.55652 | 1.237 |
| cifar | 50% | C_none | 3 | 2.52466 | 2.75685 | 1.093 |
| cifar | 50% | C_none | 30 | 2.52466 | 2.75697 | 1.093 |
| cifar | 50% | GRAIL+proj | 3 | 2.73844 | 3.17803 | 1.165 |
| cifar | 50% | GRAIL+proj | 30 | 2.73844 | 3.17824 | 1.165 |
| cifar | 75% | C_direct | 3 | 19.75597 | 23.28933 | 1.183 |
| cifar | 75% | C_direct | 30 | 19.75597 | 23.28881 | 1.183 |
| cifar | 75% | C_none | 3 | 2.61536 | 2.74371 | 1.051 |
| cifar | 75% | C_none | 30 | 2.61536 | 2.74370 | 1.051 |
| cifar | 75% | GRAIL+proj | 3 | 4.32648 | 4.68938 | 1.084 |
| cifar | 75% | GRAIL+proj | 30 | 4.32648 | 4.68937 | 1.084 |
| eurosat | 50% | C_direct | 3 | 8.57131 | 10.16359 | 1.182 |
| eurosat | 50% | C_direct | 30 | 8.57131 | 10.16266 | 1.182 |
| eurosat | 50% | C_none | 3 | 3.06563 | 3.44545 | 1.134 |
| eurosat | 50% | C_none | 30 | 3.06563 | 3.44534 | 1.134 |
| eurosat | 50% | GRAIL+proj | 3 | 3.11469 | 3.58693 | 1.153 |
| eurosat | 50% | GRAIL+proj | 30 | 3.11469 | 3.58693 | 1.153 |
| eurosat | 75% | C_direct | 3 | 26.72532 | 30.64616 | 1.143 |
| eurosat | 75% | C_direct | 30 | 26.72532 | 30.64382 | 1.143 |
| eurosat | 75% | C_none | 3 | 3.15224 | 3.31360 | 1.053 |
| eurosat | 75% | C_none | 30 | 3.15224 | 3.31358 | 1.053 |
| eurosat | 75% | GRAIL+proj | 3 | 5.94202 | 6.31113 | 1.066 |
| eurosat | 75% | GRAIL+proj | 30 | 5.94202 | 6.31067 | 1.066 |

## A6: last-site compensation ablation

Three-seed means. The ablation uses original C_direct alpha0.001 at sites0--4 and C_none at site5.
The30epoch repair schedule is unchanged. This is diagnostic; no site rule was selected.

| Dataset | Removed/site | Budget | Method | Accuracy (%) | CE | CHECK MSE | Real parameters |
|---|---:|---:|---|---:|---:|---:|---:|
| cifar | 50% | 0 | C_direct | 50.90 | 1.48531 | 0.72753 | 19098 |
| cifar | 50% | 0 | C_none | 11.17 | 2.42333 | 1.7788 | 19098 |
| cifar | 50% | 0 | GRAIL+proj | 13.23 | 3.31346 | 1.7399 | 19098 |
| cifar | 50% | 0 | direct_sites_0_4_plain_site_5 | 45.63 | 1.62594 | 0.72923 | 19098 |
| cifar | 50% | 30 | C_direct | 55.80 | 1.26092 | 1.3852 | 19098 |
| cifar | 50% | 30 | C_none | 61.17 | 1.10858 | 1.2495 | 19098 |
| cifar | 50% | 30 | GRAIL+proj | 61.43 | 1.10020 | 1.2365 | 19098 |
| cifar | 50% | 30 | direct_sites_0_4_plain_site_5 | 60.50 | 1.10540 | 0.99477 | 19098 |
| cifar | 75% | 0 | C_direct | 26.57 | 2.27157 | 1.3184 | 5090 |
| cifar | 75% | 0 | C_none | 10.97 | 2.36421 | 2.3925 | 5090 |
| cifar | 75% | 0 | GRAIL+proj | 10.27 | 2.57740 | 2.2228 | 5090 |
| cifar | 75% | 0 | direct_sites_0_4_plain_site_5 | 18.43 | 2.18417 | 1.3222 | 5090 |
| cifar | 75% | 30 | C_direct | 26.70 | 1.92828 | 1.8282 | 5090 |
| cifar | 75% | 30 | C_none | 41.10 | 1.61954 | 2.2265 | 5090 |
| cifar | 75% | 30 | GRAIL+proj | 37.10 | 1.69487 | 2.2225 | 5090 |
| cifar | 75% | 30 | direct_sites_0_4_plain_site_5 | 38.47 | 1.69220 | 2.2132 | 5090 |
| eurosat | 50% | 0 | C_direct | 87.93 | 0.35642 | 0.59684 | 19098 |
| eurosat | 50% | 0 | C_none | 12.20 | 2.62751 | 2.0155 | 19098 |
| eurosat | 50% | 0 | GRAIL+proj | 18.77 | 4.67514 | 1.6474 | 19098 |
| eurosat | 50% | 0 | direct_sites_0_4_plain_site_5 | 81.20 | 0.69899 | 0.59791 | 19098 |
| eurosat | 50% | 30 | C_direct | 85.50 | 0.48170 | 1.6739 | 19098 |
| eurosat | 50% | 30 | C_none | 89.13 | 0.32938 | 1.1852 | 19098 |
| eurosat | 50% | 30 | GRAIL+proj | 90.27 | 0.29253 | 1.0164 | 19098 |
| eurosat | 50% | 30 | direct_sites_0_4_plain_site_5 | 89.90 | 0.30375 | 0.87977 | 19098 |
| eurosat | 75% | 0 | C_direct | 68.20 | 1.08203 | 1.2046 | 5090 |
| eurosat | 75% | 0 | C_none | 10.50 | 2.42764 | 2.1038 | 5090 |
| eurosat | 75% | 0 | GRAIL+proj | 11.23 | 4.30374 | 1.8057 | 5090 |
| eurosat | 75% | 0 | direct_sites_0_4_plain_site_5 | 38.17 | 1.84122 | 1.2082 | 5090 |
| eurosat | 75% | 30 | C_direct | 52.70 | 1.67204 | 3.1836 | 5090 |
| eurosat | 75% | 30 | C_none | 70.03 | 0.90637 | 2.2515 | 5090 |
| eurosat | 75% | 30 | GRAIL+proj | 70.63 | 0.83338 | 2.127 | 5090 |
| eurosat | 75% | 30 | direct_sites_0_4_plain_site_5 | 70.50 | 0.89103 | 2.0488 | 5090 |

[Factorial plot](factorial.pdf), [readout-ablation plot](readout_ablation.pdf).
[Numerical audit](completion_audit.json), [reporting audit](reporting_audit.json), [lossless metadata](records.zip).
