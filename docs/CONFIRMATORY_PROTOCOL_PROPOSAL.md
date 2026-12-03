# Confirmatory QNN protocol

**Status: DRAFT, version 4, December 3, 2026. Not frozen. Do not run.**
No CIFAR-10.1 or SVHN download, image/label loading, parent training or final
inference is permitted before approval of the frozen version. The idea cutoff
is **10 January 2027 (Europe/Warsaw)**. After the cutoff, review all registered
ideas/secondary hypotheses, approve and freeze the complete protocol, then run
one evaluation campaign. Nothing here schedules or automatically authorizes it.

## H1/H3/H2 definitions and revised fixed sequence

December 3 feedback changes the formal sequence to **H1 -> H3 -> H2**.
H1 and H2 remain CNN6-QNN-only hypotheses on their original evaluation domains.
ResNet-20 MUST NOT enter H1's conjunction or H2. Its only possible confirmatory
role is the optional H3 extension proposed below, awaiting explicit approval.
No real-valued confirmatory arm is added; real CNN6 remains exploratory evidence.

For CNN6 at each retained evaluation domain d, average accuracy equally over ten new
parent seeds and over evaluation images, with empirical class frequencies.
Define percentage-point contrasts:

- B0(d) = accuracy(C_direct, 0) - accuracy(GRAIL+proj, 0).
- B30(d) = accuracy(GRAIL+proj, 30) - accuracy(C_direct, 30).
- S0(d) = accuracy(C_direct, 0) - accuracy(B1a, 0).
- R0(d) = accuracy(A6, 0) - accuracy(C_none, 0).
- R30(d) = accuracy(A6, 30) - accuracy(C_none, 30).

**H1: B0(d) > 1 pp AND B30(d) > 1 pp on BOTH CIFAR-10.1 and SVHN.**
Use an intersection-union test (IUT): every one of the four paired one-sided 95%
bootstrap lower bounds must exceed +1 pp. No Bonferroni correction is applied
for this conjunction. These are marginal one-sided bounds, not simultaneous95%
intervals. A large interaction without both directional advantages does not pass.

**H2: S0(d) > 0 pp on BOTH retained domains, at ZERO repair epochs only.**
This is the B1 output-fit structure pair: same objective, sequential fitting,
parameter budget, ridge center and expanded-weight penalty; in-family versus
unrestricted fit followed immediately by Hamilton projection. Require every
one-sided 95% lower bound to exceed0 pp, using the same paired bootstrap and IUT.

H2 is tested formally ONLY if both H1 and H3 pass. If either preceding test
fails, report H2's estimate and bound as DESCRIPTIVE. Its estimand and zero
threshold are unchanged; the December 3 revision moves it behind H3. The IUT
rule replaces version1's Bonferroni-adjusted intervals.

### H3 extension: PROPOSED exact rule, awaiting review before freeze

H3 asks whether convolutional direct compensation without readout compensation
retains a zero-shot benefit while being non-inferior to plain removal after
repair. C_none is physical removal only at the identical mask/parameter budget.
For EACH retained domain require BOTH:

1. Zero epochs: R0(d) > 0 pp (superiority, no positive practical margin).
2. Thirty epochs: R30(d) > -1 pp (non-inferiority margin 1 pp; no upper bound).

Use the SAME crossed paired parent/image bootstrap as H1/H2. Let L0(d) and
L30(d) be the one-sided 95% lower bounds (5th percentiles). In the CNN6-only
design H3 passes only if
ALL FOUR conditions hold: L0(CIFAR-10.1)>0, L30(CIFAR-10.1)>-1,
L0(SVHN)>0, and L30(SVHN)>-1 pp. Equality at a boundary does not pass.
The non-inferiority component tests H0:R30<=-1 against R30>-1; a point estimate
within 1 pp alone is not confirmation. Apply IUT without a Bonferroni correction
for the conjunction, using marginal rather than simultaneous bounds.

Revised fixed sequence: **H1 -> H3 -> H2**. Test H3 formally ONLY if H1 passes;
its inference does not depend on H2. Test H2 only if H1 AND H3 pass. If H1 fails,
both H3 and H2 are DESCRIPTIVE; if H1 passes but H3 fails, only H2 is blocked.
Always report every estimate/bound regardless of gatekeeping. Do not select
a domain, epoch, BN recipe or head intervention after protected outcomes.
This gatekeeping extension is a proposal, not an already frozen decision.
Gatekeeping controls formal inference, not outcome-dependent training choices:
all registered methods/endpoints are prepared and predicted before any protected
scores are exposed. H3 training is not launched adaptively after inspecting H1.

The predefined invalid-SVHN fallback applies to baseline CNN6 H3 too: only the
two CNN6 CIFAR-10.1 conditions remain. If the optional ResNet H3 arm below is
approved, its two CIFAR-10.1 conditions also remain. The failure/narrower scope
is explicit. No replacement
SVHN parents, retraining or substitute dataset. This extension is informed by
exploratory A6 validation means and is not claimed to have been preregistered
before observing them. Any H3 outcome, including failed non-inferiority or a
blocked confirmatory test, must be reported. Do not freeze or run this extension
before the user's review and the existing post-cutoff freeze approval.

SVHN's arm-level quality gate below is the ONLY predefined data-quality scope exception:
if it fails, H1/H2 (and the proposed H3) are evaluated on CIFAR-10.1 alone
(two H1 conditions, one H2 condition and two CNN6 H3 conditions, plus the two
ResNet H3 conditions ONLY if that arm was approved before freeze). State that
narrowing prominently. Do not claim a successful
independent-task replication from an invalid SVHN arm.

## Domains and data access

| Parent training domain | Development partition | Protected evaluation |
|---|---|---|
| CIFAR-10 | Existing48,000training /1,000validation /500calibration /500held-out calibration split | CIFAR-10.1v6,2,000images |
| SVHN cropped digits | Official train only:68,257training /5,000validation | Official test,26,032images |

CIFAR-10.1v6 is a **replication under mild distribution shift** from the original
CIFAR-10 task, not an independent training task. SVHN is a separate task/arm.
Do not use SVHN extra. Original SVHN label10 maps to digit0. Use the official
[CIFAR-10.1 release](https://github.com/modestyachts/CIFAR-10.1) and
[SVHN source](https://ufldl.stanford.edu/housenumbers/).
Canonical citations: Recht2018CIFAR101, Netzer2011SVHN in references.bib.

SVHN split: fixed NumPy PCG64 seed424242. For each class c, allocate
floor(5000*N_c/73257) validation indices; distribute the remaining places by
largest fractional remainder, ties by digit ID. Permute original indices of
classes0..9 in ascending order with that generator; assign each quota to
validation and all others to training. Keep stored splits in original-index
order. All parents share the split. Compute per-channel normalization mean/std
on all remaining68,257training images after division by255.

Calibration is for the compressor, not an additional parent holdout. From SVHN
training indices, use a separate fixed PCG64 seed424244 and class order0..9:
choose50per class for calibration and the next50for held-out calibration.
These disjoint500/500subsets remain part of the parent-training split; neither
uses validation or test images. The held-out calibration subset is excluded
from compensation fitting, not from parent training. CIFAR retains its existing
disjoint calibration split and TRAIN-only normalization unchanged. This indexing
specification instantiates the approved recipe; no outcome-based selection.

December2 metadata-only exposure audit found no candidate CIFAR-10.1/SVHN data
filenames among29,573cache,19,414result and70configuration files. Text hits were
future plans and a literature mention, not local experiments. No protected
arrays were opened. This is bounded evidence about this workspace, not proof
about external/unrecorded use; disclose such exposure before the freeze.
Earlier project studies used original CIFAR-10 and EuroSAT tests; neither is
claimed to be a newly untouched endpoint.

## Parents: exact fixed recipe and SVHN quality gate

Baseline design: twenty NEW quaternion CNN6 parents, ten per training domain,
seeds31001..31010. The optional ResNet H3 proposal is specified separately below.
No extra real-valued parents. Existing CifarCNN quaternion widths8/16/32,
six convolutions, component-wise BN/ReLU, dropout0.1/0.2/0.3, pooling, global
average pooling and real10-class readout; RGB embedding(0,R,G,B). Verify73,898
actual real trainable parameters before any scientific training.

Copy the existing configs/cifar_cnn.json parent recipe exactly:
AdamW, lr0.001, minimum lr0.00001,50epochs, batch128, weight_decay0.0001,
AMP enabled, cosine schedule stepped per epoch. Select FINAL epoch50 for all
new parents, never minimum validation CE. Initialization/dropout use parent
seed; order/augmentation streams use seed+40000/+50000. Preserve the existing
training implementation's optimizer defaults and deterministic/TF32-off flags.

Use existing4-pixel zero-padding/random32x32crop. CIFAR uses its existing50%
horizontal flip; **SVHN has NO horizontal flip** in parent training or repair.
This is the only deliberate training-recipe deviation for digits. Validation,
calibration and test have no augmentation. No SVHN-specific tuning.

SVHN gate is evaluated on the fixed5,000-image validation split, before test
access: at least8of10FINAL parents must reach accuracy>=90%. All ten parents
enter the analysis regardless of individual accuracy; no exclusion, replacement
or additional seeds. Report every parent's accuracy in the supplement.

If fewer than8qualify, declare the entire SVHN arm INVALID and report all ten
validation accuracies and the gate outcome. No retuning/retraining within this
paper. Do not open its test set or silently substitute another dataset. Apply
H1/H3/H2 to CIFAR-10.1 alone under the stated fallback, label SVHN untested/invalid,
and narrow the paper's conclusions. If valid, retain ALL ten SVHN parents for
all paired methods, including those individually below90%.

## Fixed compression and repair

Remove50% of whole quaternion units at each of all six convolutions using S1:
sum absolute BN gamma across four components, retain largest scores, tie by
original index. All methods share each parent's masks and physical compact
architecture,19,098real trainables (about74.2%parameter savings, not50%).

C_direct and GRAIL+proj are the existing fixed procedures. GRAIL uses parent
activation reconstruction; direct uses sequential constrained output fitting,
centered at the existing projected GRAIL initialization. B1a uses the same
sequential output objective/center/expanded penalty as C_direct but fits densely
and immediately projects before the next consumer. No dense deployment model.
A6 retains the direct-fit convolutional consumers but performs no readout
compensation: clone the completed C_direct native model, then replace the entire
real readout state (weights AND bias) with the same-mask C_none readout. Verify
all other parameters and BN buffers are identical to the native C_direct state.
This reproduces the completed A6 definition without choosing locations based on
new validation scores. The readout remains trainable during repair; the omission
applies only to zero-epoch compensation, not to subsequent fine-tuning. C_none introduces no fitted correction. Both conditions
have the same actual compact parameter count as the other methods.

Keep ridge alpha0.001, current mean-Gram-diagonal scaling/conventions,
calibration batch100, all500calibration images in fixed order. The classifier
is real and unconstrained. Held-out calibration reports output error only;
no method/lambda/architecture/checkpoint choice uses it or validation scores.

C_direct, GRAIL+proj, A6 and C_none: save epoch0, then one30epoch FT-low trajectory per
method/parent; final epoch30 is primary. Normal BN, affine parameters trainable,
running statistics updating, dropout active. Existing AdamW lr0.0001,
minimum0.000001, decay0.0001, batch128, AMP, cosine schedule over attempted
batches, order/augmentation seeds parent+80000/+90000. Log successful updates
and AMP skips; do not add compensatory steps. Same no-flip SVHN augmentation.
B1a is evaluated ONLY at epoch0; no B1a repair or frozen-BN sweep is planned.

Baseline maximum valid-arm workload after H3:1,000parent epochs and2,400repair
epochs;80compact repair trajectories,20additional zero-epoch B1a fits;180compact
and20parent-context protected prediction arrays. H3 adds40repair trajectories
(1,200epochs) to the approved H1/H2 plan; it does not add parent seeds. These
additional runs remain PROPOSED and require the same future freeze approval. An invalid SVHN arm saves its subsequent fits,
repairs and test access; every trained parent's validation outcome is retained.

## Optional ResNet-20 arm: H3 ONLY, PROPOSAL awaiting approval

This is a concrete review proposal, NOT authorization to train or inspect new
data. Existing exploratory results do not activate it. The December 3 feedback
expressly excludes this architecture from H1 and H2. Approval must precede the
post-cutoff freeze; the base CNN6-only design remains the alternative.

**Proposed scope and decision rule.** Add only quaternion ResNet-20 trained on
CIFAR-10 and evaluated on the SAME protected CIFAR-10.1 v6 images. No ResNet SVHN
arm, extra dataset, real-valued arm or ResNet structural H2 is proposed.
Define R0_res and R30_res as A6-minus-C_none accuracy differences at 0/30 epochs.
Require their paired one-sided 95% lower bounds to exceed 0 and -1 pp,
respectively, just as in CNN6 H3. If this arm is approved, H3 is ONE conjunction
over every approved architecture/domain: six components with valid SVHN (four
CNN6 plus two ResNet), or four if the SVHN quality gate fails. Every component
must pass; no Bonferroni for this IUT. A failure in ResNet blocks formal H2
through the fixed H1 -> H3 -> H2 sequence, but cannot change the H1 result.
Never drop the architecture after its outcomes. If inclusion is declined before
freeze, H3 keeps only its four CNN6 components (two under the SVHN fallback).

**Proposed new parents.** Ten NEW CIFAR quaternion ResNet-20 parents with seeds
32001..32010, widths8/16/32, option-A shortcuts, 271,594 real trainables. Copy
configs/resnet20_baselines.json: 200 epochs, SGD momentum0.9, base LR0.1,
weight decay1e-4, batch128, AMP, 5-epoch warmup from0.01, milestones100/150
with gamma0.1, order/augmentation offsets+40000/+50000, deterministic/TF32-off.
Select FINAL epoch200 for ALL parents, replacing historical validation-best
selection prospectively; no exclusion, replacement, per-parent selection,
new architecture quality gate or retuning. Report all ten validation outcomes.
Use the existing CIFAR 48,000/1,000/500/500 split, RGB training normalization
and crop4/flip. No new CIFAR-10.1 access before the approved frozen campaign.

**Proposed compact methods.** Use the exact completed exploratory ResNet adapter:
half internal quaternion-unit removal at all nine conv1/BN1/conv2 pairs by BN1
magnitude, same masks for A6/C_none, 137,290 compact real trainables. Residual
outputs, shortcuts and readout width stay fixed. A6 clones the sequential direct
fit and restores the entire C_none readout; all other state remains identical.
Its internal projected-GRAIL initialization and fixed parent targets retain
alpha1e-3, float64 moments and fit batch50 as in the registered extension.
These are construction intermediates: no ResNet GRAIL/direct/B1a protected
endpoints are added. Repair BOTH A6 and C_none for 30 epochs with the same
normal-BN FT-low recipe, crop4/flip and +80000/+90000 paired streams. Use final30.

**Proposed inference and workload.** Within this architecture use 20,000 crossed
paired parent/image bootstrap draws, PCG64 seed424245, with the same classwise
resampling and lower-bound definition as the base protocol. Pair methods and
budgets within each parent; do not pool architectures or count shared CIFAR-10.1
images as independent datasets. All predictions, including this H3 arm, are
saved before exposing any protected score; no outcome-dependent extra training.
Add 2,000 parent epochs, 20 repair trajectories/600 epochs, 40 compact prediction
arrays and ten parent-context arrays. With a valid SVHN arm the combined ceiling
would be 30 parents/3,000 parent epochs, 100 repair trajectories/3,000 repair
epochs, 220 compact and30parent-context prediction arrays. All these additions
remain PROPOSED, separate from the already completed validation extension.

## Paired bootstrap and once-only campaign

Use20,000crossed paired bootstrap replicates, NumPy PCG64 seed424243.
Independently within each domain resample ten parent indices with replacement
and evaluation-image indices within each class, preserving observed class
counts. Use EXACTLY the same parent/image draws across all methods and both
budgets, including H2 and the proposed H3. Apply equal parent weights and empirical class weights.
The lower bound is the5th percentile (NumPy linear interpolation); use that
one-sided 95% bound for each IUT component. Also show point estimates, CE,
per-parent differences and all descriptive bounds; secondary metrics cannot
replace any hypothesis or bypass fixed-sequence gating. Do not pool parent-image pairs as independent observations or
correlate initial accuracy with improvement over itself. Bootstrap coverage
with ten parent clusters is approximate; sample size is fixed, without optional
stopping or a power guarantee.

After cutoff/review, freeze protocol, configurations, implementation, seeds,
splits and decision rules BEFORE training. After all approved parents/compact
endpoints are complete, lock their checkpoint manifest before the single
protected evaluation campaign. Record dataset hashes at the first authorized
download without changing the protocol. Protected arrays must never be used in
technical smoke checks. Integrity/reload checks use existing development data.

Save all registered predictions before exposing any protected scores. Resume
missing artifacts after an interruption under the same freeze, without
inspecting results or changing methods. Then release all domain estimates,
gates and hypothesis outcomes together. Report negative/inconclusive outcomes,
quality-gate failure and technical failures as fully as successes.

## Exploration, implementation checks and commitment

Until10January2027: exploration is validation-only on CIFAR-10/EuroSAT. Record
every new idea, question, result and comparison with B1's value in a six-page
paper in IDEAS.md. No further mechanism diagnostics without an explicit request.
New secondary hypotheses may enter only before the final reviewed freeze.

After freeze approval, use new adapters instead of changing registered sources.
Verify actual parameters, tracked variables, all quaternion-component gradients
and updates on discarded clones, official GRAIL equivalence, no-flip behavior,
paired bootstrap and exact optimizer/scaler/scheduler/RNG resume with synthetic
or allowed development data. On corrupt hashes, nonfinite states or failed
checks, stop and report rather than silently alter the recipe. No outcome-based
parent exclusion or replacement. Any scientific redesign requires review and a
new freeze before protected outcomes are observed.

The DRAFT does not promise a new method, universal inverse relation or acceptance
at IJCNN. Publish all outcomes and one consolidated evidence/report set. Parent
training and repair costs are separate; historical timings include suspension
and power changes and are not reliable prospective cost estimates.
