# Exploratory Q-ResNet-20 and real-CNN6 A6 extension

Registered before new classification measurements, December 2, 2026. User
resumed GPU work after the literature review. This is validation-only exploration,
not the DRAFT confirmatory study. No new parent training, dataset download,
test access, method selection, mechanism diagnostic or confirmatory freeze.
Idea cutoff January 10, 2027; target completion January 8. Report every outcome.

## Questions, not findings

Does direct compensation's superior zero-epoch recovery become worse than plain
removal after an equal fixed 30-epoch repair in Q-ResNet-20? Does A6, omitting
readout compensation, improve on removal at zero epochs without a large repaired
deficit? These are exploratory paired estimates, not formal H1/H2/H3 tests.
Generic ranking reversal is already in KammaWada2025POEM; sequential compensation
is described in GRAIL2026. Candidate contribution is controlled QNN evidence.

## Parents, allowed data and masks

Reuse three existing selected Q-ResNet-20 parents, seeds 2026/2027/2028, under
results/resnet20_baselines/quaternion and
results/resnet20_replication_baselines/seed_{2027,2028}/quaternion. Preserve their
historical checkpoint selection (minimum validation CE), not new parent choices.
Record selected epoch, validation accuracy/CE, parent and compact trainables.

CIFAR-10 only for Q-ResNet: use the existing allowlisted train/validation/FIT/CHECK
cache and original RGB normalization. Verify its split indices against the
ResNet parent split. FIT/CHECK are respectively alternate halves of the original
1,000 calibration images, 500 each; validation 1,000 and training 48,000.
No calibration labels enter compensation. Earlier official test exposure is
not erased; this extension performs no new test inference.

At each of nine residual blocks remove half of conv1's quaternion output units,
ranking the sum of absolute BN1 gamma over four components, ties by original
index. Keep indices sorted. Same mask for all methods. Physically narrow conv1,
BN1 and conv2's input. Stem, residual outputs, shortcuts and readout width stay
fixed. This is 50% INTERNAL unit removal, not CNN6's all-convolution removal and
not a 50% parameter reduction. Report actual compact counts and saving fraction.

## Four fixed Q-ResNet constructions

- C_none: inherited weights/buffers after physical removal; no compensation.
- GRAIL+proj: original-parent consumer-input channel Grams, official vision
  ridge convention alpha=1e-3, reconstruct all original components from retained
  components, fold into parent conv2, then weight-Frobenius Hamilton projection.
  Independent, nonsequential original-parent calibration for all nine consumers.
  Readout is unchanged because no readout input coordinates are removed.
- C_direct: start from that projected GRAIL initialization. Sequentially fit
  each conv2's pre-BN output to the fixed original parent's output, using the
  currently compressed prefix, inside the Hamilton family. Center ridge at
  that site's GRAIL initializer, alpha=1e-3 times mean reduced Gram diagonal,
  using the same existing quaternion normal equations and centered solver.
  Finally fit the unchanged-width real classifier to parent logits using its
  current compressed-prefix inputs; center ridge at inherited readout weights,
  keep its inherited bias fixed. This last fit compensates propagated feature
  errors even though the head width was not reduced. It must not be silently
  omitted: without it C_direct and A6 would be identical in this topology.
- A6: clone C_direct, restore the complete C_none readout weights and bias;
  every convolution and BN parameter/buffer must remain exactly identical.
  The readout remains trainable during repair.

Convolution stride/padding are retained; targets are pre-BN outputs before
residual addition, not post-addition features. Float64 calibration moments and
closed-form solves; checks of finite weights, normal-equation residual and
regularized objective versus the feasible prior. Fit batches of 50 throughout.
CHECK reports per-consumer and pooled output MSE, never selects weights/recipes.
Consumer biases remain absent except the inherited, fixed-during-fit readout bias.

## Real CNN6 A6 point

Both existing CIFAR and EuroSAT real controls, three parents, exactly 19,098
compact trainables. Clone the audited native sequential_dense_direct model from
results/real_valued_control, restore the whole readout from the same-mask native
C_none model and verify all other state is bitwise unchanged. This reuses the
original fit and introduces no changed fitting batch/solver. No new fit or rerun
of completed baselines. Compare with their existing normal-BN 0/30-epoch
removal-only, official GRAIL and direct endpoints. Six A6 repairs, normal BN only.

## Repair, checks, reporting and pause

All 12 Q-ResNet and six real-A6 trajectories use the unchanged FT-low recipe in
the new config: AdamW 1e-4 to 1e-6 cosine over 30 epochs, batch128, wd1e-4, AMP,
original crop4/flip augmentation, paired per-parent order/augmentation seeds
(+80000/+90000), normal BN, all surviving weights trainable. Final epoch only;
no best-checkpoint selection. Budgets 0 and 30; retain epoch histories for cost
and recovery plots, not alternative selected endpoints.

Before scientific measurements, synthetic tests must verify Hamilton projection,
exact zero-removal identity, untouched shortcuts, output-fit feasibility and A6
state isolation. Discarded-copy GPU audits must confirm tracked quaternion
parameters, gradients and updates in every component for parent and compact
models. Record environment, source/input hashes and split agreement before runs.
No prior frozen numerical module/configuration is modified.

One worker, one GPU, sequential trajectories; repository-wide lock. STOP ends
fitting between consumers and repair after batches. An interrupted repair resumes
from its last completed epoch with optimizer/AMP/scheduler and RNG states;
an interrupted native fit is recomputed from its original parent. Keep partial
and negative outcomes. Store live runs locally, consolidated CSV/report and one
verified metadata ZIP in Git; do not generate one tracked file per epoch.

Report per-seed accuracy/CE, CHECK errors and compact counts at both endpoints;
three-parent mean/SD and paired C_direct-minus-C_none, C_direct-minus-GRAIL and
A6-minus-C_none differences. Reused baselines and shared native/repair endpoints
are not independent replications. If the architecture extension supports the
question, PROPOSE adding Q-ResNet as a confirmatory arm; never add/freeze/run it
automatically. H2 would require an additional B1 pair, absent from this four-method
exploratory grid. No acceptance or first-in-literature claims follow from success.
