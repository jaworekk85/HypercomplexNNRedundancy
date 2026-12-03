# Exploratory architecture and A6 replication

**Complete December 3, 2026 at 00:40 Europe/Warsaw.** All 18 native and 18 repaired new conditions completed; numerical and independent reporting audits passed.

## Hypotheses

[Registered definitions](PROTOCOL.md). Does direct compensation finish below same-mask removal after equal repair on Q-ResNet-20? Does A6 retain useful recovery at both endpoints? These are exploratory questions, without GO gates or confirmatory tests.

## Measured results

Validation accuracy (%), three-parent mean +/- sample SD. Final 30 epochs, normal BN. Real baseline endpoints are reused, not additional independent replications.

| Architecture | Dataset | Method | Real parameters | 0 epochs | 30 epochs |
|---|---|---|---:|---:|---:|
| QResNet20 | cifar | C_none | 137290 | 12.40 +/- 2.33 | 86.30 +/- 0.44 |
| QResNet20 | cifar | GRAIL+proj | 137290 | 23.30 +/- 8.75 | 86.83 +/- 0.81 |
| QResNet20 | cifar | C_direct | 137290 | 72.17 +/- 2.04 | 85.10 +/- 1.20 |
| QResNet20 | cifar | A6 | 137290 | 69.87 +/- 3.25 | 86.97 +/- 1.29 |
| real_CNN6 | cifar | C_none | 19098 | 11.27 +/- 1.07 | 60.57 +/- 1.56 |
| real_CNN6 | cifar | official_GRAIL | 19098 | 28.70 +/- 3.00 | 61.97 +/- 1.96 |
| real_CNN6 | cifar | sequential_GRAIL | 19098 | 45.73 +/- 1.36 | 51.33 +/- 1.25 |
| real_CNN6 | cifar | C_direct | 19098 | 53.47 +/- 2.82 | 57.43 +/- 1.25 |
| real_CNN6 | cifar | A6 | 19098 | 48.47 +/- 2.83 | 59.83 +/- 1.50 |
| real_CNN6 | eurosat | C_none | 19098 | 14.37 +/- 5.66 | 88.07 +/- 0.55 |
| real_CNN6 | eurosat | official_GRAIL | 19098 | 42.40 +/- 11.23 | 87.80 +/- 1.35 |
| real_CNN6 | eurosat | sequential_GRAIL | 19098 | 83.67 +/- 0.40 | 82.87 +/- 1.53 |
| real_CNN6 | eurosat | C_direct | 19098 | 86.93 +/- 0.75 | 84.63 +/- 4.33 |
| real_CNN6 | eurosat | A6 | 19098 | 80.40 +/- 7.02 | 88.37 +/- 1.19 |

Paired accuracy differences in percentage points; positive-seed counts count the same three parent seeds, not independent domain replications.

| Architecture | Dataset | Contrast | 0 epochs | Positive seeds | 30 epochs | Positive seeds |
|---|---|---|---:|---:|---:|---:|
| QResNet20 | cifar | C_direct - C_none | +59.77 | 3/3 | -1.20 | 1/3 |
| QResNet20 | cifar | C_direct - GRAIL+proj | +48.87 | 3/3 | -1.73 | 0/3 |
| QResNet20 | cifar | A6 - C_none | +57.47 | 3/3 | +0.67 | 2/3 |
| real_CNN6 | cifar | C_direct - C_none | +42.20 | 3/3 | -3.13 | 0/3 |
| real_CNN6 | cifar | C_direct - official_GRAIL | +24.77 | 3/3 | -4.53 | 0/3 |
| real_CNN6 | cifar | A6 - C_none | +37.20 | 3/3 | -0.73 | 1/3 |
| real_CNN6 | eurosat | C_direct - C_none | +72.57 | 3/3 | -3.43 | 0/3 |
| real_CNN6 | eurosat | C_direct - official_GRAIL | +44.53 | 3/3 | -3.17 | 0/3 |
| real_CNN6 | eurosat | A6 - C_none | +66.03 | 3/3 | +0.30 | 1/3 |

[All accuracy/CE/CHECK endpoints](endpoints.csv), [means/SD](means.csv), [per-parent contrasts](paired.csv), [numerical audit](completion_audit.json), [reporting audit](reporting_audit.json), [metadata archive](metadata.zip).

## Interpretation

- Q-ResNet reproduces the mean ranking reversal on a residual architecture: direct is strongest before repair but finishes 1.20 pp below removal and 1.73 pp below projected GRAIL. The below-removal result occurs in 2/3 seeds; the remaining seed favors direct by 0.30 pp. Direct finishes below GRAIL in all 3 seeds. This supports an architectural extension of the exploratory observation, not a universal ordering.
- Q-ResNet A6 finishes 0.67 pp above removal on average (2/3 positive seeds; the other is -0.20 pp), retaining a large immediate advantage. It is not a formal non-inferiority result.
- Real A6 improves repaired accuracy relative to full direct on both datasets. It finishes 0.73 pp below removal on CIFAR and 0.30 pp above removal on EuroSAT. Thus it mitigates the direct-fit deficit, rather than establishing a uniformly superior pruning recipe.
- Q-ResNet parent/compact trainables are 271,594/137,290 (49.45% actual savings). Half internal-unit removal differs from CNN6 all-convolution removal; residual outputs/shortcuts and classifier width are unchanged. Direct fits the unchanged-width classifier to propagated features; A6 restores its inherited weights. Real CNN6 remains exactly 19,098 compact parameters.

## Limits and next decision

All results are explored validation on three existing, historically validation-selected ResNet parents; normal BN and one fixed final repair recipe. No new parent training or test access occurred. The same parents underpin several contrasts. Readout ablation is not proof of the proposed conditioning/BN mechanism. Generic ranking reversal and sequential compensation have prior art (LITERATURE.md).

The evidence warrants PROPOSING Q-ResNet as a confirmatory architecture arm, subject to user approval and an exact new-parent/data/selection recipe. Do not silently add it to the DRAFT or freeze/run it. H2 would additionally need the matched B1 pair, absent from this four-method exploratory grid. The current H1/H2/H3 definitions and protected-data prohibition remain unchanged. No further mechanism diagnostics or extra experiments are queued.
