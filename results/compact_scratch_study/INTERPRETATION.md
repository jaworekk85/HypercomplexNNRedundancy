# Exact compact scratch baseline: completed interpretation

Recorded2026-11-28. Completed at15:59:54Europe/Warsaw(14:59:54UTC), six models,
45primary snapshots plus six validation-selected snapshots. Worker exited.
[Report](REPORT.md),[summary](summary.json),[protocol](PROTOCOL.md),
[completion audit](completion_audit.json).

## Hypothesis

Does inheriting and repairing a compressed Hamilton network provide an advantage
over directly training the exact compact architecture? This is a practical
baseline and also informs the interpretation of dependence on a trained parent.
It does not test Hamilton algebra versus real-valued unrestricted networks.

## Measured results

All planned6models completed, with248003successful/248100attempted updates,
97AMP skips. The completion audit passed875unique frozen source/input hashes
and102model/logit artifacts. Each snapshot was saved and reloaded exactly.
No official test inference. Each setting uses three existing seed identifiers;
scratch initialization uses seed+120000 and contains no pretrained tensors.

Primary final-epoch validation means, accuracy and CE:

| Setting | Condition | Accuracy (%) | CE |
|---|---|---:|---:|
| CIFAR-10 | Fresh compact scratch,200epochs |90.700|0.387246|
| CIFAR-10 | Intact fixed-set grouping +30epoch repair |91.333|0.293681|
| CIFAR-10 | Whole-unit energy selection +30epoch repair |91.167|0.294302|
| CIFAR-10 | Whole-unit search +30epoch repair |90.967|0.294606|
| CIFAR-10 | Component search +30epoch repair |91.333|0.294243|
| EuroSAT | Fresh compact scratch,50epochs |96.267|0.117125|
| EuroSAT | Intact fixed-set grouping +30epoch repair |94.800|0.142922|
| EuroSAT | Whole-unit energy selection +30epoch repair |94.800|0.140145|
| EuroSAT | Whole-unit search +30epoch repair |95.033|0.137431|
| EuroSAT | Component search +30epoch repair |94.833|0.140431|

These are the same compact architectures:232266real trainables for CIFAR,
44794for EuroSAT. Comparators come from the separately frozen
`results/grouping_repair_curve/summary.json`and
`results/component_selection_study/summary.json`; interventions/masks and
optimization recipes are not pooled as a single experiment.

Scratch final seed accuracies2026/2027/2028:
CIFAR91.2/89.5/91.4%;EuroSAT96.4/96.0/96.4%.
Relative to whole-unit search, final scratch-minus-inherited seed gaps are
+0.7/-1.7/+0.2ppCIFAR(mean-0.267pp)and+1.9/+0.4/+1.4ppEuroSAT(mean+1.233pp).
Relative to component search, mean scratch-minus-inherited gaps are-0.633pp
CIFAR and+1.433ppEuroSAT. Final scratch accuracy does not consistently beat
inherited compression in both settings.

The prespecified **secondary** minimum-validation-CE scratch checkpoints occur
at101/102/103CIFAR epochs and47/45/48EuroSAT epochs. Secondary mean accuracy/CE:
CIFAR91.200%/0.282217;EuroSAT96.600%/0.113004. In particular, CIFAR final CE
is substantially worse than validation-selected CE. Do not silently replace the
primary final endpoint with the secondary one, or compare a selected scratch
endpoint to a fixed repaired endpoint without labeling the different selection.
This checkpoint dependence limits broad conclusions about calibration/optimization;
the measurements alone do not identify its cause.

## Budget accounting

CIFAR scratch:200epochs of SGD(lr0.1,warmup,milestone decay),75000attempts/model.
EuroSAT scratch:50epochs of AdamW(lr0.001,epoch-wise cosine),7700attempts/model.
Inherited compact models receive30epochs AdamW(lr0.0001,cosine)after parent
training and physical selection/refitting. This matches architecture, not total
optimization budget, learning rate or wall time. It is a source-recipe baseline,
not an exact reproduction of the parent trainer's first-batch audit behavior.

If each parent is charged to one resulting compact model, inheritance includes
200parent+30compact epochs on CIFAR or50parent+30compact epochs on EuroSAT,
plus selection/refitting. If an existing parent serves multiple deployments,
parent costs may be amortized; report that scenario explicitly. Attempts or
epochs across different widths are not FLOPs. No speedup/compute-efficiency
claim follows from these accuracy tables.

## Interpretation for the explanatory paper

On EuroSAT, the same small Hamilton architecture attains higher validation
accuracy from scratch than the tested inherited/repaired conditions. Thus the
lower repaired accuracy is not an unavoidable capacity ceiling of that compact
architecture. It also does not establish that scalar regrouping helped: the
scratch model still uses ordinary Hamilton groups and never inherited a channel
selection from a parent. Better learning rates/longer repair could change the
inheritance comparison; no universal retraining superiority is established.

On CIFAR, inherited final models have a modest average accuracy advantage over
scratch, with seed-dependent signs and marked checkpoint dependence of scratch
CE. These findings support separating representational constraints from the
optimization path. They do not by themselves identify a causal mechanism for
the different settings, because data, architecture, encoding and training recipes
all differ. Grouping sensitivity is not proof of learned quaternion entities.

This baseline closes a reviewer gap; it is established practice
(Liu2019RethinkingPruning), not a novel method or sufficient contribution by
itself. The basic-research contribution still needs a precise statement about
which competing explanation our controls distinguish beyond prior literature.
All outcomes are from previously explored validation/CHECK; no significance,
equivalence, universal algebraic advantage or publication probability is claimed.

## Technical provenance

Pre-registration checks had no failures; exact architecture/logit replay and
discarded-copy gradient/update checks are retained in [readiness](readiness.json)
and [supplementary replays](supplementary_replays.json). This is source-recipe
anchoring rather than exact trainer replay: the old EuroSAT trainer audited its
first batch in FP32, whereas scratch training used AMP throughout after auditing
a discarded copy.

This study is complete. Current manuscript and evaluation decisions are in the
[research plan](../../docs/PLAN_IJCNN2027.md); no rerun is authorized here.
