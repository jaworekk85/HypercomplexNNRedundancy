# CIFAR fixed-site compression severity

Status: completed

## Hypothesis and protocol

Under the same CIFAR parent family, three intervention sites and repair recipe, stronger compact-architecture reduction may increase the residual intact-minus-mixed gap. A flat, reversed or policy-dependent contrast is equally reportable.

18 trajectories: 2 compression levels x 3 assignments x 3 existing source seeds. Compress the SAME internal sites0/7/8 at both levels: 14.050384% or42.151152% fewer whole-model real trainables. Stage outputs, residual shortcuts, encoding and dataset remain fixed. The old14.480438% two-site study is historical context, NOT the mild arm of this comparison. No third level, new parent, algebra, selector or scratch grid is automatically queued.

Exact settings, selection/fit rules, endpoints and frozen hashes: `protocol.json`.

## Measured validation results

| Seed | Level | Assignment | Real trainables | Initial (%) | Final (%) | Final CE |
|---|---|---|---:|---:|---:|---:|
| 2026 | mild | free_100_0 | 233434 | 71.50 | 89.60 | 0.323977 |
| 2026 | mild | original | 233434 | 88.00 | 90.90 | 0.307014 |
| 2026 | mild | role_100_0 | 233434 | 71.20 | 90.10 | 0.311943 |
| 2026 | strong | free_100_0 | 157114 | 29.80 | 87.50 | 0.393812 |
| 2026 | strong | original | 157114 | 67.70 | 88.20 | 0.370072 |
| 2026 | strong | role_100_0 | 157114 | 52.60 | 87.30 | 0.372059 |
| 2027 | mild | free_100_0 | 233434 | 70.00 | 90.60 | 0.262163 |
| 2027 | mild | original | 233434 | 88.80 | 91.80 | 0.288673 |
| 2027 | mild | role_100_0 | 233434 | 73.10 | 90.80 | 0.307064 |
| 2027 | strong | free_100_0 | 157114 | 49.60 | 88.60 | 0.357106 |
| 2027 | strong | original | 157114 | 73.40 | 89.70 | 0.319351 |
| 2027 | strong | role_100_0 | 157114 | 49.40 | 88.00 | 0.362186 |
| 2028 | mild | free_100_0 | 233434 | 70.90 | 89.60 | 0.314057 |
| 2028 | mild | original | 233434 | 89.30 | 91.80 | 0.297106 |
| 2028 | mild | role_100_0 | 233434 | 72.70 | 89.00 | 0.334774 |
| 2028 | strong | free_100_0 | 157114 | 47.50 | 87.60 | 0.364183 |
| 2028 | strong | original | 157114 | 66.30 | 89.50 | 0.322326 |
| 2028 | strong | role_100_0 | 157114 | 54.10 | 88.20 | 0.340480 |

## Interpretation boundaries

At fixed epoch30 report original-minus-role/free accuracy gaps in pp and mixed-minus-original CE per source seed and level. Primary severity interaction is (strong gap minus mild gap), separately for each mixing policy and metric, with descriptive means and all3seed values. No outcome-selected epoch, draw, policy or pooled independence assumption. Do not infer equivalence, significance, monotonicity over untested levels or learned semantics from this pilot alone.

Report all31epoch metrics and snapshots0/1/3/10/30, initial accuracy/CE, gap reduction and actual counts/savings. Save per-image validation/CHECK logits and labels for paired analyses. Fit/check losses and projection errors are supporting diagnostics, not selection criteria. Compression changes attainable capacity and optimization difficulty together; this experiment identifies dependence within this fixed protocol, not a unique mechanism.

One mixed draw per policy; three source seeds share the explored split. No novelty, significance,
equivalence, global compression rule or learned-semantics conclusion is automatic.

Prior art (canonical references.bib): He2016ResNet, He2017ChannelPruning, GaudetMaida2018DeepQuaternion, Comminiello2024InductiveBiases, Vecchi2020, Lakens2017Equivalence.

## Completed-study interpretation (2026-11-29)

All 18 trajectories completed at 2026-11-29 00:47:35 Europe/Warsaw. The final audit
passed 453 frozen source/input hashes and 180 snapshot artifact hashes. No official
test inference. The following descriptive means use the prespecified final epoch30.

### Measured means across three source parents

| Whole-model savings | Assignment | Accuracy (%) | CE |
|---|---|---:|---:|
| 14.05% | Intact | 91.50 | 0.297598 |
| 14.05% | Role-preserving mixed | 89.97 | 0.317927 |
| 14.05% | Role-free mixed | 89.93 | 0.300066 |
| 42.15% | Intact | 89.13 | 0.337250 |
| 42.15% | Role-preserving mixed | 87.83 | 0.358242 |
| 42.15% | Role-free mixed | 87.90 | 0.371700 |

| Mixing policy | Accuracy gap, mild (pp) | Strong (pp) | Strong minus mild (pp) | CE-gap interaction |
|---|---:|---:|---:|---:|
| Role-preserving mixed | 1.533 | 1.300 | -0.233 | +0.000663 |
| Role-free mixed | 1.567 | 1.233 | -0.333 | +0.031982 |

### Interpretation and unresolved questions

The registered directional expectation of a larger residual accuracy gap at
stronger compression is not supported by these descriptive means. The role-free
accuracy-gap interaction is negative in all three seeds (-0.6/-0.1/-0.3 pp);
the role-preserving interaction changes sign (+0.1/+0.7/-1.5 pp). Compression
reduces absolute accuracy in every condition, while intact remains above both
mixed assignments in every seed and level at epoch30. Thus the result is not
evidence of an absent grouping effect or practical equivalence.

Cross-entropy qualifies the accuracy result: the role-free CE-gap interaction
is positive in all three seeds (+0.006776/+0.064266/+0.024905; mean +0.031982).
The role-preserving CE interaction is inconsistent across seeds (mean +0.000663).
Do not summarize this as a universally null severity effect. Accuracy and CE
provide different views, without establishing a specific calibration mechanism.

Both new arms share sites0/7/8 and their source masks are nested. The historical
two-site 14.48% arm is not interchangeable with this mild arm; its smaller
accuracy gaps do not identify a causal site effect on their own. Two tested
sizes and one mixed draw per policy do not establish a general severity curve.

The pilot resolves a robustness question within the registered protocol but
does not by itself establish a new method, learned group semantics or sufficient
IJCNN contribution. No significance/equivalence test or new causal mechanism is
claimed. Next assess the contribution with this metric-dependent result included;
no additional training or test evaluation is automatically queued.

## Saved-logit explanation of the accuracy/CE disagreement (2026-11-29)

### Hypotheses and analysis scope

Post hoc diagnostic authorized after observing the aggregate discrepancy: is
the CE interaction associated with changed decisions, shared mistakes, isolated
tail losses, or global confidence scale? Analyze all18prespecified epoch30
checkpoints, without selecting an epoch or model. Only saved logits/labels are
read; there are no model forward passes, weight updates or official-test access.

Raw accuracy and CE replay the saved metrics (CE tolerance1e-6). Image labels
match across conditions. Temperature scaling (Guo2017Calibration) fits one
positive scalar per model by CHECK NLL, using500images disjoint from the1000
validation images and supervised TRAIN. Validation results below remain explored,
not a new blind confirmation. Positive temperature leaves all decisions unchanged.

### Measured validation results

| Saving | Assignment | Raw CE | CHECK-temperature-scaled CE | Accuracy (%) |
|---|---|---:|---:|---:|
| 14.05% | original | 0.297598 | 0.255290 | 91.50 |
| 14.05% | role_100_0 | 0.317927 | 0.292122 | 89.97 |
| 14.05% | free_100_0 | 0.300066 | 0.282297 | 89.93 |
| 42.15% | original | 0.337250 | 0.319189 | 89.13 |
| 42.15% | role_100_0 | 0.358242 | 0.344236 | 87.83 |
| 42.15% | free_100_0 | 0.371700 | 0.357016 | 87.90 |

| Policy | Seed | Raw CE severity interaction | After CHECK temperature scaling |
|---|---:|---:|---:|
| role_100_0 | 2026 | -0.002942 | -0.014980 |
| role_100_0 | 2027 | +0.024445 | +0.004943 |
| role_100_0 | 2028 | -0.019516 | -0.025316 |
| free_100_0 | 2026 | +0.006776 | -0.007790 |
| free_100_0 | 2027 | +0.064266 | +0.033243 |
| free_100_0 | 2028 | +0.024905 | +0.007010 |

For role-free mixing the mean CE severity interaction falls from+0.031982
to+0.010821(66.2%reduction), with remaining per-seed signs negative/positive/
positive. Role-preserving mean changes from+0.000663to-0.011784. Every model
has lower validation CE after scaling; temperatures range1.1245--1.6640.

Important distinction: the strong role-free mixed-minus-intact CE gap itself
does NOT disappear. It changes from0.034451to0.037828. The mild gap changes
from0.002468to0.027007: intact mild models benefit more from scaling. Therefore
do not describe this as calibration eliminating the strong grouping penalty.

### Exact paired decomposition

For each image define delta=NLL_mixed-NLL_intact. Partition by whether both
models are correct, both wrong, intact-only correct(lost), or mixed-only
correct(gained). Sum(delta in stratum)/1000gives an additive CE-gap contribution.
The table subtracts each mild contribution from its strong counterpart. Stratum
members may change with severity; this is an accounting identity, not mediation.

| Role-free CE interaction contribution | Raw | After temperature scaling |
|---|---:|---:|
| both_correct | -0.005015 | -0.008733 |
| both_wrong | +0.032526 | +0.018036 |
| lost | -0.007391 | -0.001473 |
| gained | +0.011863 | +0.002991 |

Raw both-wrong contributions to the CE gap average-0.031274at mild compression
and+0.001252at strong compression. Loss of this mild advantage accounts for
+0.032526of the net+0.031982interaction; other strata partly cancel. The net
effect is therefore not explained just by an increased count of classification
errors or a loss change on jointly correct images.

The ten largest positive per-image interaction contributions account for about
26--27%of gross positive contributions across seeds. Positive and negative
contributions substantially cancel, so dividing selected positive tails by the
small net effect would misleadingly suggest that a few images explain everything.

### Interpretation, limits and reproducibility

The severity interaction is sensitive to confidence scale. A standard correction
trained on separate saved CHECK logits attenuates it, while preserving accuracy,
and weakens consistency across seeds. This is compatible with a substantial
confidence-scale contribution; it does not causally allocate66.2%of the effect,
prove that the residual is calibration error, or identify learned quaternion
structure. NLL and Brier mix calibration/discrimination; ECE is bin/sample-size
dependent. Three seeds share one explored split, with one mixed draw per policy.
No significance, novelty or publication-readiness claim follows automatically.

The calibration method is established prior art, not a proposed method. Official
PMLR BibTeX and9metadata fields were verified under canonical Guo2017Calibration;
raw export/retrieval notes are in docs/literature/exports/2026-11-29/calibration.
An initial publisher-export parser failed before balanced inline extraction;
no SciPy is installed, so inverse-temperature NLL is solved by deterministic
convex derivative bisection. Eight numerical tests passed, including a known
temperature solution, unchanged predictions and additive signed decompositions.

Reproduce: `.venv-cuda/Scripts/python.exe -B -m scripts.analyze_severity_logits`.
Source/input hashes, versions and complete metrics: [analysis JSON](logit_analysis/summary.json).
All6000seed/policy/image interactions: [CSV](logit_analysis/validation_image_interactions.csv).
Illustration: [confidence diagnostics](logit_analysis/confidence_diagnostics.pdf).
