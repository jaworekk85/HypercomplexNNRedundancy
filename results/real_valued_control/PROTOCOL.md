# Real-valued CNN6 control: preregistered exploratory comparison

Registered before new scientific runs, December1. Paper direction: analysis of
zero-shot recovery versus repairability; inverse ordering in tested settings is
a hypothesis to characterize, not a universal conclusion. In-family versus
post-fit projection is secondary. No further mechanism diagnostics are queued.
This comparison uses explored validation only and no new test access. Sources,
configuration, original inputs and software environment are hash-frozen before
classification evaluation. The later confirmatory study is NOT authorized here.

## Question and hypotheses

Does the zero-epoch versus30epoch ordering reversal also occur in conventional
real-valued CNN6 counterparts at the same actual compact parameter counts?
Repairability is evaluated by fixed-final accuracy after an equal30epoch budget,
not only by its increase over initial accuracy. Correlation between A0 and
(A30-A0) is mathematically coupled and is not primary evidence of an inverse
relationship. No claim is made that all method pairs/settings must reverse.

## Parents, data and architecture

Reuse all existing real CNN6 parents with seeds2026/2027/2028 for CIFAR and
EuroSAT. Six separate real parents; report their validation accuracy/CE and
parameter counts. CIFAR uses the original RGB CifarCNN real constructor;
EuroSAT uses FourBandCNN real with its actual four-band input. No RGB substitution
for EuroSAT and no new parent training or checkpoint choice. Both use the same
existing allowed train/validation/FIT/CHECK data cache and source normalization.
FIT500 images selects/fits without labels; CHECK500 images reports consumer
output errors without labels. Repair uses the original training split/labels.
Earlier studies accessed official tests; this comparison adds no test inference.

Compact targets are exactly42034,19098,5090real trainable parameters, corresponding
to QNN25/50/75% whole-unit removal/site. Labels denote QNN-equivalent budgets,
not identical scalar-channel removal fractions in real networks. Report actual
six-layer widths and removal fractions. No masked weights or dummy parameters.

Width rule, data/accuracy-independent: source widths are16,16,32,32,64,64. For
each QNN-equivalent fraction let nominal widths be the source widths times its
retained fraction. Enumerate independent integer widths within+/-2of each nominal
value, clipped to[1,source width]. Minimize lexicographically:
(1) absolute parameter-count error;
(2) sum_i ((width_i-nominal_i)*64/source_width_i)^2;
(3) the six-width tuple.
Both input conventions have exact matches. Independent widths within blocks are
allowed; inherited convolutions are physically compacted with the existing
verified routine. Parent architecture and topology are unchanged otherwise.

Expected widths (conv1throughconv6), verified against the physical count before
freeze, are:

| Dataset | QNN-equivalent removal | Compact scalar widths | Real parameters |
|---|---:|---|---:|
| CIFAR |25%|11,13,25,25,46,50|42034|
| CIFAR |50%|7,8,16,17,31,34|19098|
| CIFAR |75%|3,4,9,7,18,16|5090|
| EuroSAT |25%|14,12,25,23,49,48|42034|
| EuroSAT |50%|8,8,15,15,33,34|19098|
| EuroSAT |75%|4,4,8,7,18,16|5090|

For each parent/site retain the requested count of scalar channels with largest
absolute BN gamma; break ties by original index and store kept indices sorted.
Same mask for all four methods/recipes at each budget. This is the real scalar
analogue of the previous fixed BN-magnitude selector, not a new selector.

## Four fixed compensation conditions

1. C_none: physical removal with inherited parameters and BN buffers.
2. official_GRAIL: original nonsequential activation-reconstruction ridge,
   reconstructed from original parent activations and folded into consumers.
   Execute the reviewed, unmodified standalone official compensation class to
   verify actual CNN6 merged weights for both datasets/all seeds/budgets. The
   numerical adapter is unchanged GRAIL, not the original ResNet pipeline.
3. sequential_GRAIL: same activation objective, fitting on the current compact
   prefix against original parent activations, with immediate folding per site.
4. sequential_dense_direct: fit current consumer inputs to fixed original parent
   pre-BN outputs, shallow to deep, with unconstrained real consumer weights.
   Center ridge at original nonsequential GRAIL weights (there is no Hamilton
   projection in any real model); keep readout bias fixed as previously.

Use the existing verified solvers/adapters. Alpha0.001 throughout; no ridge sweep,
selection or new mechanism intervention. GRAIL uses its original zero-centered
activation-map penalty with mean Gram diagonal+1e-12; direct uses centered output
ridge scaled by mean patch-Gram diagonal. These are operational procedures in
different regularization variables; the comparison is not a pure loss-only effect.

## Repair and endpoints

Budgets0and30, normal and frozen BN, unchanged FT-low optimizer/LR/weight-decay/
AMP/augmentation and order streams. Frozen BN fixes running buffers and leaves
affine trainable/dropout active, using the already verified adapter. Budget0 is
identical across recipes; evaluate once and report explicit artifact aliases.
Fixed-final endpoints, no best epoch or recipe tuning. Exactly72native conditions,
144new30epoch repair trajectories (4320epochs),288endpoint rows including the
two recipe labels for native results. Report attempted/successful AMP updates.

Report validation accuracy, CE, deployed pooled/per-site CHECK consumer-output
MSE, parent metrics, real parameter counts, widths, seeds, versions and wall cost.

## Prespecified ranking analysis

Primary diagnostic contrast: sequential_dense_direct minus official_GRAIL at
each endpoint, paired by dataset/parent/budget/BN recipe. A direct-to-GRAIL
reversal requires delta0>0anddelta30<0, strictly on unrounded accuracies; ties
are neither wins nor reversals. Report both differences, reversal counts/3 and
opposite-direction reversals without selecting a favorable budget/recipe.

Also report all six unordered method pairs, per-seed0/30rankings (midranks for
ties), Spearman correlation between the four initial and four final accuracies
within a fixed dataset,parent,budget,recipe; undefined correlations stay undefined.
Do not pool different compression strengths/datasets to manufacture correlation.
Report ranks of three-seed mean accuracies separately from per-seed ranks and
mean correlations. No formal confirmatory p-value/acceptance gate on three seeds.
Negative/absent reversals are findings and do not trigger another diagnostic grid.

## Checks and execution

Test exact width counts versus actual compact models, RGB/four-band constructors,
official-class/adaptor equivalence, real direct fitting without any Hamilton
projection, fixed masks and ranking signs/ties. Verify gradients/updates on
discarded real-model clones and preserve prior QNN implementation audit evidence.
Freeze hashes before scientific results. Shared GPU lock, new study-local STOP,
epoch-resumable checkpoints, temporary keep-awake and bounded Windows I/O retries.
Raw runs remain local; consolidated inline report/CSVs/figures/verified ZIP.

## After completion: separate proposal, no automatic runs

Prepare a confirmatory protocol for ONE primary hypothesis, approximately10NEW
parent seeds per dataset, evaluated once on untouched CIFAR-10.1 and one unused
dataset. Audit prior exposure by metadata only; do not open new evaluation arrays.
Define the paired seed/image bootstrap, pairing, endpoint, direction, practical
effect threshold and multiplicity handling before evaluation. Propose the full
protocol to the user and await approval before parent training/evaluation.
This registration does not authorize those confirmatory runs or data access.

## Measurements

Pending. Results go in REPORT.md and consolidated tables.
