# Real-valued CNN6 control

## Hypotheses and fixed definitions

[Preregistered protocol](PROTOCOL.md). Exploratory validation only; no new test access or confirmatory runs.
Analysis-paper thesis: zero-shot recovery and fixed-budget repairability are distinct; inverse ordering is tested rather than assumed.
Exact compact trainable parameter counts match QNN budgets; scalar widths/removal fractions differ and are reported.
Normal/frozen BN share the same native0epoch artifacts. This is a real counterpart control, not an algebra-only causal comparison.
Repairability means final30epoch accuracy; correlation with gain A30-A0 is not used as primary evidence.

## Measurements

{"confirmatory_runs_authorized": false, "endpoint_rows": 288, "endpoints_expected": 288, "native_conditions": 72, "native_expected": 72, "repair_expected": 144, "repair_trajectories": 144, "test_access": false, "updated_utc": "2026-12-02T16:57:35.378855+00:00"}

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
| eurosat | 50% | 19098 | normal_BN | 14.37 -> 88.07 | 42.40 -> 87.80 | 83.67 -> 82.87 | 86.93 -> 84.63 |
| eurosat | 50% | 19098 | frozen_BN | 14.37 -> 85.93 | 42.40 -> 87.90 | 83.67 -> 84.20 | 86.93 -> 86.67 |
| eurosat | 75% | 5090 | normal_BN | 11.03 -> 69.03 | 20.30 -> 67.70 | 63.77 -> 39.23 | 69.43 -> 52.07 |
| eurosat | 75% | 5090 | frozen_BN | 11.03 -> 67.03 | 20.30 -> 68.13 | 63.77 -> 45.40 | 69.43 -> 52.70 |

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
| eurosat | 50% | frozen_BN | +44.53 | -1.23 | 3/3 | 0/3 |
| eurosat | 50% | normal_BN | +44.53 | -3.17 | 3/3 | 0/3 |
| eurosat | 75% | frozen_BN | +49.13 | -15.43 | 3/3 | 0/3 |
| eurosat | 75% | normal_BN | +49.13 | -15.63 | 3/3 | 0/3 |

## Interpretation and limitations

Report all signs, ties and undefined rank correlations. Three explored parent seeds do not establish a confirmatory claim.
GRAIL reconstructs activations with a zero-centered map ridge; direct fitting regularizes consumers around nonsequential GRAIL.
Exact compact parameter counts do not equal identical feature widths or identical parent training trajectories.
Earlier studies used official tests. No new test inference or method/recipe selection occurs here.

## Next step awaiting separate approval

After this comparison, propose ONE primary confirmatory hypothesis with about10new parent seeds per dataset, untouched CIFAR-10.1 plus one unused dataset, and paired bootstrap CIs. No confirmatory training/evaluation is authorized.

<!-- final-real-control -->

## Observed scope

At50/75% QNN-equivalent removal, sequential direct starts above official GRAIL and finishes below it in 24/24 paired parent/budget/BN cases.
These cases reuse six parents; they are not24independent parent replications.
At25% with frozen BN, mean direct-minus-GRAIL accuracy remains positive after repair on both datasets (+0.10pp CIFAR, +0.33pp EuroSAT).
Thus the reversal also occurs in real CNNs, but is not universal across the tested compression/BN settings. This does not identify a shared causal mechanism or an algebra-only effect.

## Execution provenance

[Power and suspension notes](execution_notes.json) retain the original timing records.
An epoch includes30364.9seconds of wall time across system suspension; later sessions include battery work and explicit travel pauses before AC resumption.
Raw wall times are not active GPU time or a fair unadjusted cost comparison; no guessed suspension interval is subtracted. Numerical recipes and frozen sources were unchanged.

## Parent validation metrics

| Dataset | Seed | Accuracy (%) | CE | Real parameters |
|---|---:|---:|---:|---:|
| cifar | 2026 | 74.70 | 0.720713 | 72954 |
| cifar | 2027 | 77.00 | 0.678343 | 72954 |
| cifar | 2028 | 74.90 | 0.679385 | 72954 |
| eurosat | 2026 | 96.40 | 0.098092 | 73098 |
| eurosat | 2027 | 95.80 | 0.113752 | 73098 |
| eurosat | 2028 | 96.50 | 0.105408 | 73098 |
| cifar | mean | 75.53 | 0.692814 | 72954 |
| eurosat | mean | 96.23 | 0.105751 | 73098 |

## Exact compact budgets and scalar widths

Widths are chosen solely from trainable parameter counts before validation evaluation. No padding or masked sparsity.

| Dataset | QNN-equivalent removal | Parameters | Six real scalar widths |
|---|---:|---:|---|
| cifar | 25% | 42034 | 11,13,25,25,46,50 |
| cifar | 50% | 19098 | 7,8,16,17,31,34 |
| cifar | 75% | 5090 | 3,4,9,7,18,16 |
| eurosat | 25% | 42034 | 14,12,25,23,49,48 |
| eurosat | 50% | 19098 | 8,8,15,15,33,34 |
| eurosat | 75% | 5090 | 4,4,8,7,18,16 |

## Within-setting rank association

Each Spearman correlation pairs four method accuracies before and after repair for ONE parent/budget/recipe.
These are averages of per-parent correlations, not a correlation pooled across datasets/compression levels.
If any seed is undefined, the three-seed mean remains undefined. Ranks of mean accuracies are reported separately in method_ranks.csv.

| Dataset | QNN-equivalent removal | BN | Mean Spearman A0 vs A30 | Defined seeds |
|---|---:|---|---:|---:|
| cifar | 25% | frozen_BN | -0.200 | 3/3 |
| cifar | 25% | normal_BN | -0.450 | 3/3 |
| cifar | 50% | frozen_BN | -0.200 | 3/3 |
| cifar | 50% | normal_BN | -0.600 | 3/3 |
| cifar | 75% | frozen_BN | -0.067 | 3/3 |
| cifar | 75% | normal_BN | -0.733 | 3/3 |
| eurosat | 25% | frozen_BN | +0.733 | 3/3 |
| eurosat | 25% | normal_BN | +0.105 | 3/3 |
| eurosat | 50% | frozen_BN | -0.063 | 3/3 |
| eurosat | 50% | normal_BN | -0.800 | 3/3 |
| eurosat | 75% | frozen_BN | -0.867 | 3/3 |
| eurosat | 75% | normal_BN | -0.733 | 3/3 |

[Normal-BN ranking curves](ranking_normal_BN.pdf); [frozen-BN ranking curves](ranking_frozen_BN.pdf).
Figure error bars are sample SD across three parent seeds. Native recipe aliases are not independent replicates.
[Numerical audit](completion_audit.json); [reporting audit](reporting_audit.json); [lossless metadata](records.zip).

**Next required action:** prepare the separate confirmatory protocol for human review. No new parent training or untouched-data evaluation is authorized.
