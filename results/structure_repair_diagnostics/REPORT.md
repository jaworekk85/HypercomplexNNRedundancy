# Structure isolation and repair mechanism B1--B3

## Hypotheses and fixed definitions

[Protocol](PROTOCOL.md). Diagnostic, no GO gates, explored validation only, no test access or method selection.
B1a projects each dense output fit immediately before fitting the next site; center/expanded-weight ridge matches C_direct.
B1b fits activation reconstruction maps in the Hamilton family; center/expanded-map ridge matches sequential GRAIL+proj.
The readout is real and its activation map remains unconstrained. Stacked-rank checks document map/kernel constraint equivalence.
B3 fixes BN running buffers, keeps affine parameters trainable and dropout active; all other FT-low settings are unchanged.

## Measurements

Queue status: **completed**. B1: 36/36 new cells; B2: 24/24 loss replays; B3: 240/240 endpoints.
All inline accuracies are percentages, differences are percentage points (pp), and means require all three parent seeds.
CHECK MSE is the deployed pre-BN consumer-output error against the original parent.

## B1: matched structure comparisons, zero epochs

Output difference = **C_direct minus B1a**. Activation difference = **B1b minus sequential GRAIL+proj**.
Positive-seed counts use strictly positive unrounded paired accuracy differences; ties are not positive.
Penalty centers/spaces and real parameter counts match within each pair. The two objectives regularize different variables.

| Dataset | Removed/site | B1a dense+proj (%) | C_direct (%) | Direct - B1a (pp) | Positive seeds | B1b in-family (%) | Seq. GRAIL+proj (%) | B1b - Seq. GRAIL (pp) | Positive seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 25% | 61.73 | 68.10 | +6.37 | 3/3 | 64.33 | 61.50 | +2.83 | 3/3 |
| CIFAR-10 | 50% | 41.37 | 50.90 | +9.53 | 3/3 | 41.47 | 39.60 | +1.87 | 2/3 |
| CIFAR-10 | 75% | 27.67 | 26.57 | -1.10 | 1/3 | 21.43 | 25.83 | -4.40 | 0/3 |
| EuroSAT | 25% | 92.50 | 94.73 | +2.23 | 3/3 | 94.43 | 92.23 | +2.20 | 3/3 |
| EuroSAT | 50% | 83.03 | 87.93 | +4.90 | 3/3 | 82.67 | 78.90 | +3.77 | 3/3 |
| EuroSAT | 75% | 65.53 | 68.20 | +2.67 | 2/3 | 62.13 | 54.83 | +7.30 | 3/3 |

**Rank check: 90/90 available convolution constraints have full column rank** (90 expected).
No rank-deficient constraints were found. Full column rank supplies a Hamilton left inverse and the stated map/kernel constraint equivalence.

[B1 absolute accuracy, CE, CHECK MSE and parameter counts](B1_structure.csv); [per-seed differences](B1_paired_differences.csv); [per-site CHECK](B1_CHECK_sites.csv); [ranks and singular values](B1_rank_checks.csv).
The paired-difference CSV retains new-minus-reference signs; only the output comparison is reversed in the inline table to show C_direct minus B1a.

## B2: augmentation, batch-stat BN and first-epoch loss spikes

Augmentation and batch-stat BN changes are relative to normal zero-epoch inference. BN validation probes keep dropout disabled.
Spike = maximum CE over every first-epoch training minibatch / iteration1 CE before its update. Each seed has its own ratio; the table averages those ratios.
Spike3 and Spike30 retain the complete3/30epoch cosine schedules; only the first epoch is replayed. Training includes dropout, augmentation and AMP.

| Dataset | Removed/site | Method | Normal accuracy (%) | Augmentation change (pp) | Batch-stat BN change (pp) | Batch-stat BN accuracy (%) | Spike3 | Spike30 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 50% | C_direct | 50.90 | -6.13 | -6.40 | 44.50 | 1.237 | 1.237 |
| CIFAR-10 | 50% | A6 | 45.63 | -5.30 | -2.93 | 42.70 | 1.170 | 1.170 |
| CIFAR-10 | 75% | C_direct | 26.57 | -4.70 | -7.97 | 18.60 | 1.183 | 1.183 |
| CIFAR-10 | 75% | A6 | 18.43 | -1.97 | -0.87 | 17.57 | 1.078 | 1.078 |
| EuroSAT | 50% | C_direct | 87.93 | -1.87 | -68.17 | 19.77 | 1.182 | 1.182 |
| EuroSAT | 50% | A6 | 81.20 | -2.30 | -59.03 | 22.17 | 1.120 | 1.120 |
| EuroSAT | 75% | C_direct | 68.20 | -5.07 | -53.80 | 14.40 | 1.143 | 1.143 |
| EuroSAT | 75% | A6 | 38.17 | -3.00 | -25.77 | 12.40 | 1.108 | 1.108 |

A6 = direct fitting at sites0--4, plain removal at the real readout (site5).
[All validation modes and CE](B2_modes.csv); [BN/augmentation changes, including their combination](B2_BN_augmentation.csv); [per-seed initial/max loss and spike ratios](B2_loss_spikes.csv).

## B3: normal versus frozen BN at3and30epochs

All120frozen-BN endpoints retain fixed running buffers with trainable affine parameters. Other FT-low settings are identical.
Original84normal controls are reused and36missing normal controls are new. Budgets3and30have separate full cosine schedules.
Paired differences = frozen minus normal, averaged over the three matched parent seeds.

| Dataset | Removed/site | Method | Epochs | Normal BN (%) | Frozen BN (%) | Paired difference (pp) | CE difference | CHECK MSE difference |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 50% | A6 | 3 | 52.80 | 52.90 | +0.10 | +0.01670 | -0.082559 |
| CIFAR-10 | 50% | A6 | 30 | 60.50 | 60.47 | -0.03 | +0.00796 | +0.12902 |
| CIFAR-10 | 50% | C_direct | 3 | 49.00 | 45.63 | -3.37 | -0.22089 | -0.055464 |
| CIFAR-10 | 50% | C_direct | 30 | 55.80 | 57.40 | +1.60 | -0.07366 | -0.53865 |
| CIFAR-10 | 50% | C_none | 3 | 48.50 | 43.23 | -5.27 | +0.16543 | +0.036929 |
| CIFAR-10 | 50% | C_none | 30 | 61.17 | 58.60 | -2.57 | +0.08612 | +0.0058921 |
| CIFAR-10 | 50% | GRAIL+proj | 3 | 51.33 | 47.53 | -3.80 | +0.17092 | -0.13275 |
| CIFAR-10 | 50% | GRAIL+proj | 30 | 61.43 | 61.03 | -0.40 | +0.02896 | -0.20088 |
| CIFAR-10 | 50% | sequential_GRAIL+proj | 3 | 19.83 | 24.50 | +4.67 | -0.08365 | -0.19164 |
| CIFAR-10 | 50% | sequential_GRAIL+proj | 30 | 43.87 | 51.83 | +7.97 | -0.16240 | -0.33062 |
| CIFAR-10 | 75% | A6 | 3 | 27.00 | 26.83 | -0.17 | +0.04647 | -0.31049 |
| CIFAR-10 | 75% | A6 | 30 | 38.47 | 39.70 | +1.23 | -0.01303 | -0.25574 |
| CIFAR-10 | 75% | C_direct | 3 | 17.73 | 18.50 | +0.77 | -0.44245 | -0.17817 |
| CIFAR-10 | 75% | C_direct | 30 | 26.70 | 27.73 | +1.03 | -0.04021 | -0.27056 |
| CIFAR-10 | 75% | C_none | 3 | 25.67 | 19.93 | -5.73 | +0.13457 | +0.35249 |
| CIFAR-10 | 75% | C_none | 30 | 41.10 | 36.17 | -4.93 | +0.11689 | +0.64753 |
| CIFAR-10 | 75% | GRAIL+proj | 3 | 22.70 | 19.90 | -2.80 | +0.06508 | -0.041039 |
| CIFAR-10 | 75% | GRAIL+proj | 30 | 37.10 | 35.60 | -1.50 | +0.02000 | +0.14916 |
| CIFAR-10 | 75% | sequential_GRAIL+proj | 3 | 15.13 | 11.33 | -3.80 | -0.71090 | -0.37906 |
| CIFAR-10 | 75% | sequential_GRAIL+proj | 30 | 16.63 | 25.37 | +8.73 | -0.24532 | -0.12564 |
| EuroSAT | 50% | A6 | 3 | 83.23 | 83.30 | +0.07 | -0.01236 | -0.089217 |
| EuroSAT | 50% | A6 | 30 | 89.90 | 90.13 | +0.23 | -0.01243 | +0.090432 |
| EuroSAT | 50% | C_direct | 3 | 82.00 | 77.73 | -4.27 | -0.10614 | -0.017232 |
| EuroSAT | 50% | C_direct | 30 | 85.50 | 87.63 | +2.13 | -0.09731 | -0.75823 |
| EuroSAT | 50% | C_none | 3 | 74.97 | 66.77 | -8.20 | +0.24225 | +0.32113 |
| EuroSAT | 50% | C_none | 30 | 89.13 | 86.17 | -2.97 | +0.08882 | +0.80986 |
| EuroSAT | 50% | GRAIL+proj | 3 | 81.27 | 74.60 | -6.67 | +0.22564 | +0.033345 |
| EuroSAT | 50% | GRAIL+proj | 30 | 90.27 | 89.27 | -1.00 | +0.03473 | -0.051112 |
| EuroSAT | 50% | sequential_GRAIL+proj | 3 | 53.93 | 51.83 | -2.10 | -2.31848 | -0.25928 |
| EuroSAT | 50% | sequential_GRAIL+proj | 30 | 74.80 | 79.80 | +5.00 | -0.31171 | -1.2345 |
| EuroSAT | 75% | A6 | 3 | 53.13 | 56.60 | +3.47 | -0.02984 | -0.38192 |
| EuroSAT | 75% | A6 | 30 | 70.50 | 73.73 | +3.23 | -0.09340 | -0.27706 |
| EuroSAT | 75% | C_direct | 3 | 59.80 | 50.33 | -9.47 | -0.81885 | -0.30636 |
| EuroSAT | 75% | C_direct | 30 | 52.70 | 57.63 | +4.93 | -0.30637 | -1.6227 |
| EuroSAT | 75% | C_none | 3 | 42.43 | 34.43 | -8.00 | +0.32101 | +0.13591 |
| EuroSAT | 75% | C_none | 30 | 70.03 | 66.33 | -3.70 | +0.07431 | +2.4511 |
| EuroSAT | 75% | GRAIL+proj | 3 | 48.53 | 37.50 | -11.03 | +0.34383 | -0.32376 |
| EuroSAT | 75% | GRAIL+proj | 30 | 70.63 | 72.33 | +1.70 | +0.03066 | -0.4614 |
| EuroSAT | 75% | sequential_GRAIL+proj | 3 | 34.73 | 21.57 | -13.17 | -5.14859 | -0.44398 |
| EuroSAT | 75% | sequential_GRAIL+proj | 30 | 47.20 | 38.23 | -8.97 | -0.09338 | -1.0015 |

[All endpoints, CE and CHECK values](B3_repair.csv); [per-seed frozen-minus-normal differences](B3_paired_differences.csv).

## Interpretation and limitations

All outcomes, including negative accuracy/CE changes, are retained. BN and readout effects may interact.
These are diagnostic interventions in the specified protocol, not a universal mechanism or selected deployment rule.
Any future method rule must use FIT/CHECK and be proposed to the user before use.
Earlier studies used official tests; this extension adds no test inference.

[Structure-pair figure](structure_pairs.pdf); [frozen-BN figure](frozen_bn.pdf); [numerical audit](completion_audit.json); [reporting audit](reporting_audit.json); [lossless metadata](records.zip).
