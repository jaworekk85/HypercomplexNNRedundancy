# Real-valued CNN6 control

## Hypotheses and fixed definitions

[Preregistered protocol](PROTOCOL.md). Exploratory validation only; no new test access or confirmatory runs.
Analysis-paper thesis: zero-shot recovery and fixed-budget repairability are distinct; inverse ordering is tested rather than assumed.
Exact compact trainable parameter counts match QNN budgets; scalar widths/removal fractions differ and are reported.
Normal/frozen BN share the same native0epoch artifacts. This is a real counterpart control, not an algebra-only causal comparison.
Repairability means final30epoch accuracy; correlation with gain A30-A0 is not used as primary evidence.

## Measurements

{"confirmatory_runs_authorized": false, "endpoint_rows": 276, "endpoints_expected": 288, "native_conditions": 72, "native_expected": 72, "repair_expected": 144, "repair_trajectories": 132, "test_access": false, "updated_utc": "2026-12-02T13:42:51.462923+00:00"}

[Parent validation metrics](parents.csv), [all endpoints with CE/CHECK errors](endpoints.csv), [all paired reversals](paired_reversals.csv), [per-seed Spearman correlations](rank_correlations.csv), [method rankings](method_ranks.csv).

### Three-seed mean accuracy: before -> after30epochs

| Dataset | QNN-equivalent removal | Params | BN | Removal | Official GRAIL | Sequential GRAIL | Sequential direct |
|---|---:|---:|---|---:|---:|---:|---:|
| cifar | 25% | 42034 | normal_BN | 33.83 -> 71.00 | 61.53 -> 71.33 | 66.83 -> 70.00 | 69.47 -> 70.73 |
| cifar | 25% | 42034 | frozen_BN | 33.83 -> 71.00 | 61.53 -> 71.17 | 66.83 -> 70.47 | 69.47 -> 71.27 |
| cifar | 50% | 19098 | normal_BN | 11.27 -> 60.57 | 28.70 -> 61.97 | 45.73 -> 51.33 | 53.47 -> 57.43 |
| cifar | 50% | 19098 | frozen_BN | 11.27 -> 58.63 | 28.70 -> 61.43 | 45.73 -> 54.90 | 53.47 -> 58.93 |
| cifar | 75% | 5090 | normal_BN | 10.17 -> 33.40 | 11.20 -> 32.43 | 23.13 -> 22.97 | 29.77 -> 26.33 |
| cifar | 75% | 5090 | frozen_BN | 10.17 -> 29.37 | 11.20 -> 36.23 | 23.13 -> 31.63 | 29.77 -> 29.20 |
| eurosat | 25% | 42034 | normal_BN | 54.70 -> 94.53 | 86.90 -> 94.83 | 94.00 -> 94.30 | 94.87 -> 94.73 |
| eurosat | 25% | 42034 | frozen_BN | 54.70 -> 94.33 | 86.90 -> 94.93 | 94.00 -> 94.83 | 94.87 -> 95.27 |
| eurosat | 50% | 19098 | normal_BN | 14.37 -> 88.07 | 42.40 -> 87.80 | pending | pending |
| eurosat | 50% | 19098 | frozen_BN | 14.37 -> 85.93 | 42.40 -> 87.90 | pending | pending |
| eurosat | 75% | 5090 | normal_BN | pending | pending | pending | pending |
| eurosat | 75% | 5090 | frozen_BN | pending | pending | pending | pending |

### Primary diagnostic pair: sequential direct minus official GRAIL

| Dataset | QNN-equivalent removal | BN | Difference0 (pp) | Difference30 (pp) | Direct-to-GRAIL reversals | Opposite reversals |
|---|---:|---|---:|---:|---:|---:|
| cifar | 25% | frozen_BN | +7.93 | +0.10 | 2/3 | 0/3 |
| cifar | 25% | normal_BN | +7.93 | -0.60 | 3/3 | 0/3 |
| cifar | 50% | frozen_BN | +24.77 | -2.50 | 3/3 | 0/3 |
| cifar | 50% | normal_BN | +24.77 | -4.53 | 3/3 | 0/3 |
| cifar | 75% | frozen_BN | +18.57 | -7.03 | 3/3 | 0/3 |
| cifar | 75% | normal_BN | +18.57 | -6.10 | 3/3 | 0/3 |
| eurosat | 25% | frozen_BN | +7.97 | +0.33 | 0/3 | 0/3 |
| eurosat | 25% | normal_BN | +7.97 | -0.10 | 2/3 | 0/3 |

## Interpretation and limitations

Report all signs, ties and undefined rank correlations. Three explored parent seeds do not establish a confirmatory claim.
GRAIL reconstructs activations with a zero-centered map ridge; direct fitting regularizes consumers around nonsequential GRAIL.
Exact compact parameter counts do not equal identical feature widths or identical parent training trajectories.
Earlier studies used official tests. No new test inference or method/recipe selection occurs here.

## Next step awaiting separate approval

After this comparison, propose ONE primary confirmatory hypothesis with about10new parent seeds per dataset, untouched CIFAR-10.1 plus one unused dataset, and paired bootstrap CIs. No confirmatory training/evaluation is authorized.
