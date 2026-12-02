# Compensation follow-up diagnostics D1--D4

## Hypotheses and fixed definitions

Diagnostic extension, no GO gates. Validation was explored; no test access and no lambda selection.
Possible mechanisms include projection convention, conditioning, large weights, BN shift and augmentation sensitivity.
D4 varies only direct ridge. GRAIL alpha stays 0.001. The original ridge center is GRAIL+projection, not zero or C_none.
Each local fit is a direct float64 linear solve with relative normal-equation residual <=1e-8; there is no iterative convergence criterion.
This local solution depends on the penalty center. The multilayer fit is sequential, not a joint closed-form network solution.
Zero-centered controls at alpha 0.1/1 keep the same GRAIL starting network, targets and fitting order; the readout bias remains fixed.
[Frozen protocol](PROTOCOL.md).

## Measurements

Queue status: **completed**. Updated: 2026-11-30T04:34:27.440129+00:00.
All accuracies below are percentages. CE is uncalibrated cross entropy. Means weight the three parent seeds equally.

### D1: existing zero-epoch logits only

| Dataset | Removed/site | Method | Accuracy (%) | CE |
|---|---:|---|---:|---:|
| cifar | 25% | C_none | 30.07 | 1.987115 |
| cifar | 25% | C_bn | 49.33 | 1.412541 |
| cifar | 25% | C_merge | 41.20 | 1.627980 |
| cifar | 25% | GRAIL-dense | 64.17 | 0.990025 |
| cifar | 25% | GRAIL+proj | 42.07 | 1.665723 |
| cifar | 25% | C_feat | 54.20 | 1.276107 |
| cifar | 25% | C_direct | 68.10 | 0.958663 |
| cifar | 50% | C_none | 11.17 | 2.423329 |
| cifar | 50% | C_bn | 20.47 | 2.318640 |
| cifar | 50% | C_merge | 12.93 | 2.429796 |
| cifar | 50% | GRAIL-dense | 34.33 | 1.816461 |
| cifar | 50% | GRAIL+proj | 13.23 | 3.313462 |
| cifar | 50% | C_feat | 18.03 | 2.265686 |
| cifar | 50% | C_direct | 50.90 | 1.485308 |
| cifar | 75% | C_none | 10.97 | 2.364205 |
| cifar | 75% | C_bn | 11.10 | 2.550367 |
| cifar | 75% | C_merge | 9.70 | 2.352066 |
| cifar | 75% | GRAIL-dense | 10.53 | 2.562976 |
| cifar | 75% | GRAIL+proj | 10.27 | 2.577399 |
| cifar | 75% | C_feat | 12.20 | 2.448191 |
| cifar | 75% | C_direct | 26.57 | 2.271571 |
| eurosat | 25% | C_none | 35.90 | 2.384557 |
| eurosat | 25% | C_bn | 64.80 | 1.154678 |
| eurosat | 25% | C_merge | 49.00 | 1.913564 |
| eurosat | 25% | GRAIL-dense | 91.37 | 0.245245 |
| eurosat | 25% | GRAIL+proj | 49.17 | 2.623858 |
| eurosat | 25% | C_feat | 83.27 | 0.461966 |
| eurosat | 25% | C_direct | 94.73 | 0.152908 |
| eurosat | 50% | C_none | 12.20 | 2.627507 |
| eurosat | 50% | C_bn | 24.33 | 2.862333 |
| eurosat | 50% | C_merge | 17.13 | 3.241121 |
| eurosat | 50% | GRAIL-dense | 55.13 | 1.387773 |
| eurosat | 50% | GRAIL+proj | 18.77 | 4.675141 |
| eurosat | 50% | C_feat | 28.67 | 2.812893 |
| eurosat | 50% | C_direct | 87.93 | 0.356423 |
| eurosat | 75% | C_none | 10.50 | 2.427636 |
| eurosat | 75% | C_bn | 11.60 | 2.977505 |
| eurosat | 75% | C_merge | 10.73 | 2.852381 |
| eurosat | 75% | GRAIL-dense | 23.87 | 4.046967 |
| eurosat | 75% | GRAIL+proj | 11.23 | 4.303744 |
| eurosat | 75% | C_feat | 14.00 | 3.660382 |
| eurosat | 75% | C_direct | 68.20 | 1.082031 |

[Complete per-seed/mean table](D1_zero_epoch.csv). 126 original logit artifacts; 42 means; zero new inference/training runs.
CE recomputed in float64 agrees with archived batched float32 CE within 1e-6. Hash checks passed.

### D2: projection convention and site attribution

Available identity checks: 90/90 convolution consumers (18 models).
Maximum expanded-weight change: 0; every available check has bitwise-identical logits.
[Identity checks](D2_identity.csv), [single-site and cumulative projections](D2_site_projection.csv).
Single-site projection starts from GRAIL-dense; the cumulative path projects shallow to deep. Real readout is not projected.
Native GRAIL+proj is below C_none in four seed/fraction cases. The dense starting point and non-additive interactions are retained.

| Dataset | Seed | Removal | Dense (%) | All projected (%) | C_none (%) | Largest single-site drop from dense (pp; site index) |
|---|---:|---:|---:|---:|---:|---|
| cifar | 2026 | 75% | 10.20 | 9.90 | 12.80 | +0.30; site 3 |
| cifar | 2027 | 75% | 11.40 | 10.00 | 10.10 | -1.40; site 3 |
| eurosat | 2027 | 50% | 64.70 | 12.20 | 12.30 | -37.30; site 0 |
| eurosat | 2027 | 75% | 17.60 | 10.00 | 11.10 | -6.80; site 4 |

A most damaging single-site perturbation need not explain the joint drop; see the complete cumulative results.

### D3: conditioning and stability

[Per-site Gram/weight table](D3_conditioning.csv), [BN/augmentation table](D3_validation_modes.csv), [iteration loss traces](D3_first_epoch_losses.csv).
Norms use Hamilton-expanded real weights. Compare against both the full parent and the same-size retained parent block.
Batch-stat BN is evaluated on cloned models with dropout disabled. Validation-updated buffers never enter fitting or repair.
Training augmentation uses the original crop/flip recipe, a fixed seed+90000 generator and paired validation batches.
Iteration losses are exact-recipe replays because historical per-iteration logs did not exist.
The 3-epoch replay verifies the complete final state/logits; the 30-epoch replay verifies only its first epoch, retaining the full 30-epoch schedule.
The frozen AMP recipe can skip optimizer steps on overflow while its scheduler advances on attempted batches; counts and warnings are retained.

| Dataset | Removal | Site | Direct/retained-parent Frobenius ratio (seed mean) | Max ridge Gram condition across seeds |
|---|---:|---:|---:|---:|
| cifar | 50% | 0 | 1.396 (3 seeds available) | 873.4 |
| cifar | 50% | 1 | 1.385 (3 seeds available) | 154.7 |
| cifar | 50% | 2 | 1.301 (3 seeds available) | 974.5 |
| cifar | 50% | 3 | 1.781 (3 seeds available) | 240.7 |
| cifar | 50% | 4 | 1.435 (3 seeds available) | 524.5 |
| cifar | 50% | 5 | 8.861 (3 seeds available) | 3644 |
| cifar | 75% | 0 | 1.777 (3 seeds available) | 404.4 |
| cifar | 75% | 1 | 1.632 (3 seeds available) | 140.6 |
| cifar | 75% | 2 | 2.004 (3 seeds available) | 686.3 |
| cifar | 75% | 3 | 2.900 (3 seeds available) | 207.4 |
| cifar | 75% | 4 | 2.192 (3 seeds available) | 385.3 |
| cifar | 75% | 5 | 28.192 (3 seeds available) | 5542 |
| eurosat | 50% | 0 | 1.270 (3 seeds available) | 1818 |
| eurosat | 50% | 1 | 1.358 (3 seeds available) | 278.9 |
| eurosat | 50% | 2 | 1.389 (3 seeds available) | 1106 |
| eurosat | 50% | 3 | 1.882 (3 seeds available) | 1310 |
| eurosat | 50% | 4 | 1.697 (3 seeds available) | 7410 |
| eurosat | 50% | 5 | 9.457 (3 seeds available) | 1.317e+04 |
| eurosat | 75% | 0 | 1.599 (3 seeds available) | 925.1 |
| eurosat | 75% | 1 | 1.824 (3 seeds available) | 163.7 |
| eurosat | 75% | 2 | 2.567 (3 seeds available) | 1093 |
| eurosat | 75% | 3 | 2.702 (3 seeds available) | 412.1 |
| eurosat | 75% | 4 | 2.560 (3 seeds available) | 2110 |
| eurosat | 75% | 5 | 27.372 (3 seeds available) | 7502 |

### D4: complete ridge trade-off

All prescribed alphas are reported in numerical order; no validation-selected best alpha or final lambda rule.
[Every endpoint](D4_all_endpoints.csv), [per-seed 0-to-30 curves](D4_tradeoff_per_seed.csv), [three-seed curves](D4_tradeoff_means.csv).
Budget 3 and budget 30 are separately scheduled runs, not intermediate checkpoints of one schedule.
Alpha0.001/GRAIL-centered endpoints reuse original results after exact native replay; they are not new independent runs.

| Dataset | Removal | Center | Alpha | Accuracy 0 (%) | Accuracy 30 (%) | CE 0 | CE 30 |
|---|---:|---|---:|---:|---:|---:|---:|
| cifar | 50% | grail | 0.001 | 50.90 | 55.80 | 1.48531 | 1.26092 |
| cifar | 50% | grail | 0.01 | 51.57 | 56.40 | 1.44535 | 1.22760 |
| cifar | 50% | grail | 0.1 | 51.03 | 58.80 | 1.41983 | 1.16697 |
| cifar | 50% | grail | 1.0 | 43.03 | 59.63 | 1.59738 | 1.15738 |
| cifar | 50% | grail | 10.0 | 27.03 | 59.10 | 1.88946 | 1.16919 |
| cifar | 50% | zero | 0.1 | 48.07 | 56.93 | 1.48497 | 1.19824 |
| cifar | 50% | zero | 1.0 | 27.80 | 48.17 | 2.00010 | 1.42352 |
| cifar | 75% | grail | 0.001 | 26.57 | 26.70 | 2.27157 | 1.92828 |
| cifar | 75% | grail | 0.01 | 26.47 | 27.70 | 2.23956 | 1.90195 |
| cifar | 75% | grail | 0.1 | 26.57 | 28.70 | 2.20731 | 1.85084 |
| cifar | 75% | grail | 1.0 | 20.23 | 31.60 | 2.25720 | 1.81996 |
| cifar | 75% | grail | 10.0 | 14.90 | 31.87 | 2.29165 | 1.76713 |
| cifar | 75% | zero | 0.1 | 25.30 | 29.17 | 2.20054 | 1.86280 |
| cifar | 75% | zero | 1.0 | 17.37 | 25.00 | 2.32733 | 1.97492 |
| eurosat | 50% | grail | 0.001 | 87.93 | 85.50 | 0.35642 | 0.48170 |
| eurosat | 50% | grail | 0.01 | 87.17 | 87.93 | 0.36678 | 0.38421 |
| eurosat | 50% | grail | 0.1 | 84.73 | 89.07 | 0.44120 | 0.31810 |
| eurosat | 50% | grail | 1.0 | 78.37 | 88.83 | 0.63445 | 0.32043 |
| eurosat | 50% | grail | 10.0 | 61.87 | 88.77 | 1.11462 | 0.32041 |
| eurosat | 50% | zero | 0.1 | 82.33 | 88.20 | 0.51648 | 0.34266 |
| eurosat | 50% | zero | 1.0 | 65.10 | 83.93 | 1.05283 | 0.45163 |
| eurosat | 75% | grail | 0.001 | 68.20 | 52.70 | 1.08203 | 1.67204 |
| eurosat | 75% | grail | 0.01 | 66.80 | 58.40 | 1.08627 | 1.35159 |
| eurosat | 75% | grail | 0.1 | 58.80 | 64.30 | 1.26847 | 1.04478 |
| eurosat | 75% | grail | 1.0 | 43.43 | 65.97 | 1.69873 | 0.95692 |
| eurosat | 75% | grail | 10.0 | 24.77 | 67.73 | 2.49577 | 0.94077 |
| eurosat | 75% | zero | 0.1 | 55.43 | 60.60 | 1.39113 | 1.13796 |
| eurosat | 75% | zero | 1.0 | 27.00 | 62.50 | 2.21963 | 1.07379 |

## Interpretation and limitations

Partial results are descriptive; incomplete seed means are not promoted to three-seed conclusions.
Large coefficient norms alone do not establish harmful cancellation. BN/augmentation responses and replayed losses are diagnostic associations.
Changing ridge changes earlier prefixes and therefore later regression Grams; this is a sequential sensitivity sweep.
Any final lambda rule must use FIT/CHECK only and be proposed to the user before use.
Negative and failed checks remain in the record. No submission-readiness, causal-mechanism or method-novelty claim.
Earlier studies accessed both test datasets. This diagnostic extension adds no test inference. Optional D5 was not queued.

[Final audit](completion_audit.json), [ridge curves](D4_tradeoff.pdf), [early loss curves](D3_first_epoch_losses.pdf), [lossless metadata archive](diagnostic_records.zip).
