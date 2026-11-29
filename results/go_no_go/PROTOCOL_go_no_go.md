# Prospective go/no-go protocol, user brief v2

Status: PREPARATION; no pilot model quality outcomes have been inspected.
Registration becomes effective only when protocol.json pins this file, configs,
source dependencies, official GRAIL blobs and parent/data metadata after technical tests.
Each phase's numerical implementation is pinned before its scientific use. All GO
thresholds, endpoints and required conditions below are fixed for the whole pilot.
No frozen phase sources or predecessor studies may be silently edited.

## Approved S5 clarification, before registration

S5 = Taylor-FO (Molchanov et al., 2019) with teacher pseudo-labels.
FIT labels are frozen-parent argmax predictions. At the original eval-mode network,
all component gates equal one. For each fixed minibatch compute mean CE against
those pseudo-labels; sum gate gradients across the four components of each unit,
then average the square of that sum across minibatches. Fixed FIT order, batch100,
seed fixed. Stop and report if scores are constant/nonfinite, or if more than10%
of units have numerically zero importance. Numerical zero: score <= max(1e-24,
1e-12*maximum score); constant: range <=1e-12*max(maximum,1e-30).
The user explicitly rejected both KL-at-identity and0.9gates and authorized this
definition before protocol freeze on2026-11-29.

## Implementation choices to verify before scientific runs

- Existing parent CNN6 checkpoints and partitions, all6convolution-output sites.
- S1 means sum(abs(BN gamma)) over four components, not the different legacy
  BN-folded kernel magnitude. Fix all6parent masks before compensation; shared
  across E0methods and adaptation budgets. Tie-break by original unit index.
- Calibration collection batch100(500FITimages); repair batch128. BN-only uses
  the verified cumulative-BN implementation with5equal FIT batches, no labels.
- GRAIL official repository redirect: TWWinde/GRAIL_Compensation, commit
  ba5e48b78c6e682b387b343efb9c0300cf969ccd. Verify the unmodified generic official
  ResNet18_PruneCompensation class on actual real-valued CNN6 convolutions/readout.
  Extracting this standalone class avoids unrelated architecture/pipeline imports;
  its methods are not rewritten. It must match the adapter's merged weights<1e-6.
- GRAIL uses original-parent consumer-input Gram matrices and fits ALL original
  channels, including retained ones. Positive ridge can shrink retained columns.
  The legacy residual-only reconstruction with an exact identity on kept channels
  is therefore NOT assumed equivalent. Record the comparison numerically.
- GRAIL-dense is physically compiled, preserving original component ordering;
  GRAIL+proj uses the verified Frobenius Hamilton projector. Record projected
  energy of the total correction relative to uncompensated retained weights,
  as well as the full merged-kernel denominator, so denominators are explicit.
- C_feat and one-source C_merge reuse the verified right-Hamilton map solvers
  and folding operations. C_merge is the one-retained-source quaternion analogue;
  do not assert it reproduces every detail of Kim2020's original algorithm.
- Direct consumer fitting uses the existing Hamilton normal equations and
  centered-ridge solver. The feasible center is GRAIL+proj, alpha1e-3. Targets
  are outputs of the fixed original parent; actual compact inputs incorporate
  earlier modifications. The real final readout uses analogous real regression,
  retaining its original bias. This head is not a Hamilton convolution.
- Each budget is a separate complete run from the same native state. No reuse
  of epoch1from a3/30epoch schedule as a1epoch endpoint. Fixed final epoch only.
- Dataset guard blocks legacy test-reading loaders, test archive members,
  test partition lookup and any unapproved dataset. CIFAR reads five TRAIN
  members only. EuroSAT streams only allowed source rows into image arrays;
  raw ZIP integrity/metadata handling is not a test dataset instantiation.
  FIT/CHECK true labels are never supplied to the pilot. CHECK reports local
  teacher-output reconstruction only; classification evaluation is validation-only.
- Exact arithmetic on correct-count differences is used at GO boundaries.
  Missing runs mean PENDING, never a mechanical negative verdict.
- Optional E0b and lower-priority label-axis/Track B are not substituted for any
  required condition. Any later scope/threshold change needs user approval.
- Smoke is the first registered scientific subset: EuroSAT, seed2026,50%,
  allE0methods at budgets0/1/3. Other runs follow after smoke checks and a full
  compute estimate. Track accumulated wall/GPU hours; stop before exceeding
  twice the post-smoke estimated total. No automatic submission or acceptance claim.

## Complete governing v2 brief (verbatim)

# Task brief (v2): go/no-go pilot for re-scoping the QNN compression paper

This version replaces v1 completely.

## Context

We are deciding whether to change the main topic of our IJCNN 2027 paper (deadline 31 Jan 2027) from
"quaternion channel regrouping" to:

> **Post-hoc compensation for whole-unit removal in quaternion CNNs must stay inside the Hamilton family.
> How much does compensation fitted directly in the family gain over the standard approach (unconstrained
> compensation, then projection onto the family), and how long does the gain survive repair?**

The repository already contains most of the components: whole-unit removal, multi-channel compensation
folded into the next layer, Hamilton-constrained direct output fitting, "feature reconstruction then compose",
unconstrained fitting + Frobenius projection, BN-only recalibration, supervised repair, scratch training,
real-valued counterparts, CNN6/CNN8/Q-ResNet-20 on CIFAR-10 and EuroSAT.
**Locate and reuse these modules. Do not reimplement anything that already exists and is verified.**

The pilot must give a decision by **14 December 2026**. E0 is the primary experiment; E1–E3 support it.
Track B is a lower-priority task for the fallback paper.

## Novelty positioning (why the experiments look like this)

- **GRAIL** (Tang, Wang, Thiele, Saukh, 2026; arXiv 2602.23795; code: github.com/TWWinde/GRAIL).
  After structured pruning or folding, GRAIL fits a ridge map that reconstructs the original hidden
  activations from the retained ones, using a small unlabeled calibration set. It then merges that map into
  the consumer weights, with no labels and no fine-tuning. This is our closest prior work, in real-valued
  networks.
- **"Cut Less, Fold More"** (Saukh et al., ICLR 2026): pruning vs. folding as projections. It already
  covers regime-style analyses in real-valued networks.
- **Older work:** neuron merging (Kim et al., 2020), data-free neuron removal and merging (Srinivas & Babu,
  2015), few-sample compression (FSKD, CURL).

What is new: in a quaternion network, a GRAIL-style merge produces dense 4x4 blocks in the consumer, which
breaks the Hamilton structure. You either keep a larger non-quaternion layer, or you project onto the
family and lose part of the compensation. We claim that fitting directly in the family is the right way,
and we must show how much it gains. **Everything is measured against GRAIL.**

## Hard rules

1. **Validation and calibration splits only.** Do not instantiate official test loaders, CIFAR-10.1 or any
   other held-out dataset. Add a guard that raises an exception if pilot code touches them.
2. **Pre-register before running.** Write `PROTOCOL_go_no_go.md` with all conditions, endpoints and the
   GO thresholds below, then hash-freeze it together with the configs. Do not change thresholds after seeing
   results; record any deviation in `DEVIATIONS.md` with a reason.
3. **Primary endpoint:** final-epoch validation accuracy. Secondary: validation cross-entropy. No best-epoch
   selection.
4. **Pairing.** Within a parent seed, all conditions share the removal mask (unless the selection criterion
   is the variable), data order and augmentation streams. Report per-seed values and paired differences.
   Random draws are not independent seeds; label them accordingly.
5. **Label-free fitting.** Selection and compensation use FIT images and the teacher only, never labels,
   CHECK or validation. CHECK is used only to report local errors. GRAIL uses its own calibration-set
   protocol, but with **the same FIT images** as our methods.
6. Keep failed runs and errors in the logs. Do not modify frozen studies of the grouping paper.
7. Do not spend time on literature search; it is handled separately.

## Shared setup

- Architecture: **CNN6** (quaternion) on **CIFAR-10** and **EuroSAT**, the three existing parent seeds.
- Removal levels: **25 / 50 / 75 % of whole quaternion units per site**, sites as in the existing
  compensation study.
- Default selection for E0, E2 and E3: BN scale magnitude (S1 below), unless E1 is GO, in which case E2
  and E3 use the E1 winner.
- Record actual whole-model real parameter counts for every compact model.

## Compensation methods

| ID | Method | Still a quaternion network? |
|----|--------|-----------------------------|
| `C_none` | Plain removal, no compensation | yes |
| `C_bn` | BN-only recalibration on FIT | yes |
| `C_merge` | Neuron merging (Kim et al., 2020) in quaternion form: each removed unit is compensated by one retained unit. Probably identical to our existing pairwise compensation; confirm and document. | yes |
| `GRAIL-dense` | GRAIL: ridge reconstruction of the original hidden activations from the retained ones, merged into the consumer, left unconstrained. **Not** a Hamilton layer; report its real parameter count. Reference only. | no |
| `GRAIL+proj` | `GRAIL-dense`, then the merged consumer projected onto the Hamilton family (Frobenius, block-wise) | yes |
| `C_feat` | Our existing "feature reconstruction then compose" with Hamilton constraint | yes |
| `C_direct` | Our Hamilton-constrained direct fit of the consumer to the parent's original consumer outputs | yes |

GRAIL implementation:
- The official code targets ResNet-18, ViT and LLaMA, so you will probably need to reimplement its
  objective for our CNN6.
- Verify the reimplementation: on the **real-valued CNN6** counterpart, run the official code and our
  reimplementation on the same mask and FIT images. Merged weights must match to relative difference < 1e-6.
  If the official code cannot be run on CNN6, document why and verify against its equations instead.
- Check whether `C_feat` without the Hamilton constraint is equivalent to the GRAIL objective, and report
  the result.

## E0 (primary): constrained compensation vs. GRAIL

Runs:
- Every compensation method above.
- Removal levels 25 / 50 / 75 %.
- Adaptation budgets **0, 1 and 3 epochs** (common repair recipe; each budget is a separate complete run
  with its own cosine schedule).
- Also report:
  - consumer-output reconstruction error on CHECK for every method;
  - the fraction of compensation energy removed by projection in `GRAIL+proj`.

Optional E0b, if time permits: on the real-valued CNN6 counterparts at 50 %, compare unconstrained direct
output fitting with GRAIL. This tests whether direct output fitting beats activation reconstruction outside
quaternion networks too.

**E0 GO** (pre-registered): at 50 % removal and 0 epochs, `C_direct` minus `GRAIL+proj` is at least
**+1.0 pp** in mean paired difference on **both** datasets, and positive in at least **5 of 6**
(dataset, seed) pairs.

## E1 (secondary): joint unit selection

Selection criteria (whole units, same number removed per site), all with `C_direct`:

| ID | Criterion |
|----|-----------|
| S0 | Random (3 fixed draws per parent) |
| S1 | BN scale magnitude (sum of abs(gamma) over the 4 components) |
| S2 | L2 norm of the unit's producer kernel |
| S3 | Activation energy on FIT (existing) |
| S4 | Existing pairwise-reconstruction mask |
| S5 | First-order Taylor importance (Molchanov et al., 2019) using teacher KL as the loss |
| S6 | Greedy backward elimination: at each step remove the unit whose removal, after `C_direct` refit on FIT, gives the smallest consumer-output error on a held-out half of FIT |
| S7 | GRAIL's Gram-based selection, adapted to whole quaternion units |

Implementation notes for S6:
- Implement brute-force refitting first, because the networks are small.
- Add a fast Gram-matrix / Schur-complement path only if it is needed, and verify that it matches brute
  force (relative difference < 1e-8) in a unit test.

Runs: removal levels 25 / 50 / 75 %, budgets 0 and 1 epoch.

**E1 GO** (pre-registered): at 50 % and 0 epochs, S6 minus the best of {S1–S5, S7} (best by mean, per
dataset) is at least +1.0 pp in mean on both datasets, and positive in at least 5 of 6 pairs.

## E2: how long does the gain survive repair?

Conditions at 25 / 50 / 75 %:
- `C_direct`
- `GRAIL+proj`
- `C_none`
- `C_bn`
- scratch: the compact architecture trained from scratch with the parent recipe

Budgets: **1 / 3 / 10 / 30 epochs**. Each budget is a separate complete run with its own full cosine
schedule. For scratch, report both equal-epoch budgets and the full source recipe, and log the parent's
training cost separately.

Label axis (lower priority; 50 % removal, budgets 1 / 3 / 10, `C_direct` and `GRAIL+proj`):
- 0 % labels: KD from the frozen parent with soft targets (KL, T = 4) on TRAIN images without labels; also
  hard teacher pseudo-labels for continuity with earlier results
- 100 % labels: plain cross-entropy; and cross-entropy + KD (alpha = 0.5)

**E2 GO** (pre-registered): at the **3-epoch** budget, at 25 % **and** 50 %, on both datasets:
- `C_direct` minus `C_none` is at least **+1.0 pp** in mean and positive in at least 5 of 6 pairs, **and**
- `C_direct` minus `GRAIL+proj` is at least **+0.5 pp** in mean.

Also report, for each removal level and for both contrasts, the **crossover budget**: the smallest budget at
which the mean difference falls below 0.5 pp.

## E3: does the 75 % reversal survive LR rewinding?

At 75 % removal, both datasets, `C_direct` vs. `C_none` (and `GRAIL+proj` if cheap), budgets 10 and
30 epochs. Use two repair recipes:
- `FT-low`: current fine-tuning recipe (AdamW, lr 1e-4, cosine)
- `LR-rewind`: Renda et al. (2020) learning-rate rewinding, i.e. retrain the compensated or pruned weights
  with the parent's original LR schedule replayed over its last N epochs (N = budget)

This experiment has no GO threshold. Report whether the sign of the differences changes between recipes.

## Decision summary (computed mechanically in the report)

| Outcome | Verdict |
|---------|---------|
| E0 GO and E2 GO | **PIVOT** |
| E0 GO, E2 not GO | **PIVOT-WEAK**: the gain exists but is short-lived; report the crossover budgets |
| E0 not GO | **STAY** with the grouping paper |

E1 does not change the verdict; it decides whether joint selection is included in the paper.

## Track B (lower priority, run only when the GPU is idle): PHM relabeling test for the fallback paper

Prediction: in a PHM layer W = sum_i A_i (kron) S_i with learnable A_i, applying the **same unsigned
permutation of the 4 components in every unit** (e.g. i <-> j everywhere) can be absorbed exactly:
A_i <- Q A_i in the producer, A_i <- A_i Q^{-1} in the consumer, with BN parameters permuted accordingly.
In a quaternion layer the same relabeling cannot be absorbed.

Steps:
1. Implement a PHM conv layer (n = 4) and train 3 PHM CNN6 parents on EuroSAT, using the same seeds and
   recipe as the QNN parents.
2. Run five conditions on both PHM and QNN parents: intact; whole-unit permutation (control); uniform
   component relabeling; per-unit different relabeling; role-preserving cross-unit mixing.
3. Report the maximum absolute logit difference before any repair (expected: ~0 for PHM uniform
   relabeling and whole-unit permutation), plus validation accuracy at 0 and 30 epochs of repair.
4. Derive the transform in **our** Kronecker ordering convention and verify it numerically. Do not assume
   the ordering.

## Tests that must pass before full runs

1. The output of `C_direct` lies exactly in the Hamilton family (structure check on every 4x4 block).
2. The projection used in `GRAIL+proj` returns the Frobenius-nearest Hamilton block: the residual is
   orthogonal to the Hamilton subspace (tolerance 1e-10).
3. Synthetic check: if a removed unit equals a retained unit right-multiplied by a fixed quaternion,
   `C_direct` gives near-zero output error.
4. The GRAIL reimplementation matches the official code (or its equations) as described above.
5. The S6 fast path matches brute force (if the fast path is implemented).
6. Physical parameter counts of compact models match the analytic counts.
7. The test-set guard raises when triggered.
8. Track B: PHM uniform relabeling reproduces the logits to floating-point tolerance.

## Outputs

- `results/go_no_go/*.csv`: one row per run, with dataset, architecture, seed, removal level, selection,
  compensation, repair recipe, budget, label setting, validation accuracy, validation CE, CHECK
  reconstruction error, projected-away energy (where applicable), parameter count, wall-clock time and
  GPU-hours.
- Figures:
  - E0: paired gains of each method vs. `GRAIL+proj` at 0/1/3 epochs
  - E1: paired gains per selection criterion
  - E2: accuracy vs. budget, one panel per removal level and dataset
  - E3: sign comparison of the two repair recipes
- `REPORT_go_no_go.md`: the verdict for each pre-registered criterion and the decision-summary verdict,
  stated mechanically and without reinterpretation; crossover budgets; GRAIL verification result; a list of
  deviations. The final decision is ours.

## Milestones

| Date | Milestone |
|------|-----------|
| 1 Dec | Code located, protocol and tests written, GRAIL reimplementation verified, smoke test (1 seed, EuroSAT, 50 %) |
| 6 Dec | E0 and E1 complete |
| 11 Dec | E2 and E3 complete |
| 13 Dec | Report |

## Stop and ask before

- changing any GO threshold, endpoint or the set of conditions;
- touching any test or held-out dataset;
- spending more than about 2x the compute estimated after the smoke test;
- modifying existing frozen studies or checkpoints;
- substituting your own variant for GRAIL if the official method cannot be reproduced.