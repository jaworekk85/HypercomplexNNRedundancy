# Structure isolation and repair mechanism B1--B3

Prospective diagnostic extension, December1, deadline December3. No GO gates,
no new test access, explored validation only for classification reporting.
All three original parent seeds, both datasets and the fixed S1 whole-unit masks.
FIT500 unlabeled images fits native compensation, CHECK500 unlabeled images
measures deployed pre-BN consumer-output MSE. Repair uses the existing training
split/labels. Old sources/configurations/artifacts remain hash-frozen.

## Questions and fixed definitions

B1a: output objective, sequential dense local solve followed immediately by the
original float64 Frobenius Hamilton projector, then float32 coefficient storage.
Project EACH consumer before fitting the next site. This is not a dense whole
network fit followed by a single end-of-pipeline projection, which would change
the family of intermediate fitting inputs. Compare original C_direct, which
solves the same regularized output objective within the Hamilton family at each
site. Target original parent outputs; penalty center is the same nonsequential
GRAIL+projection weight. In the shared expanded-real weight space the penalty
is lambda||W-W_ref||_F^2, lambda=alpha mean diag(raw patch Gram), alpha0.001.
Hamilton coefficient norm has factor4 in expanded space; the constrained Gram
mean diagonal has the same factor4. Therefore original C_direct's coefficient
penalty is identical in expanded space, not a separately tuned regularizer.
The final readout is real and is not projected.

B1b: activation objective, sequential reconstruction map fitted directly within
the Hamilton family at sites0--4, then folded into the original parent consumer.
Targets are original parent consumer INPUTS, predicted from the actual current
compact prefix. Compare original sequential GRAIL+proj, which fits a dense map,
folds it, then projects the consumer. Both map fits use center ZERO and the same
expanded-map Frobenius penalty lambda||A||_F^2, with the original GRAIL convention
lambda=alpha*(mean diag(current input Gram)+1e-12). Constrained coefficients use
4lambda, including the epsilon term. Fit the full map, including retained channels.
The final real readout's map remains unconstrained in both variants.

Hamilton maps fold into Hamilton consumers by algebraic closure. Extract final
coefficients from one component column and check closure numerically; do not
Frobenius-project the constrained fit. For each convolution report the numerical
rank and singular values of the parent outgoing kernel stacked over spatial
offsets, using float64 max(shape)*eps*sigma_max tolerance. If this stacked
Hamilton operator has full column rank, a Hamilton left inverse exists, so
requiring the folded consumer to be Hamilton is equivalent to requiring its map
to be Hamilton. If rank deficient, the map restriction can be stricter; disclose
that case rather than claiming exact final-kernel feasible-set equivalence.
Output and activation pairs have matched centers/spaces WITHIN each pair; their
penalties live in different variables across objectives. No pure cross-objective
causal contribution or additive attribution is claimed.

B1: all0epochs,25/50/75%,both datasets,3seeds. Report accuracy, CE, CHECK pooled
and per-site MSE, actual real parameter counts and per-seed paired differences.

B2: original A6 native variant (direct sites0--4, plain readout at5),50/75%,both
datasets,3seeds. Repeat normal inference, training augmentation only, batch-stat
BN only and both. Dropout disabled in these cloned validation probes; generator
seed+90000, batch128, fixed validation order, no buffer reuse. Report absolute
accuracy/CE and accuracy changes in pp alongside existing C_direct controls.
Replay first epoch of the original full3/30epoch cosine schedules, normal BN,
recording every training minibatch CE. Spike=max CE / first minibatch CE before
its update. At horizon30 verify original A6 first-epoch metrics; at horizon3
verify the new complete normal-BN A6 control when available. Preserve and report
training dropout/augmentation/AMP. Do not equate loss spike ratios with native
validation-to-training loss ratios. Report whether batch-stat collapse remains.

B3: C_direct,A6,C_none,GRAIL+proj,sequential GRAIL+proj;50/75%,both datasets,
3seeds, budgets3/30 separately scheduled. One prespecified frozen-BN recipe:
all BN layers eval for every training forward; running mean/variance/counters
fixed to native values, affine parameters remain trainable in AdamW. Model and
dropout remain in training mode during repair. Optimizer, LR endpoints, weight
decay, AMP, schedule, minibatches and RNG streams are otherwise unchanged FT-low.
Verify BN buffers after every epoch and at completion; record affine changes.
Compare normal-BN controls. Reuse existing exact controls for C_direct/C_none/
GRAIL+proj (both budgets) and A6(30); run missing normal A6(3) and sequential
GRAIL+proj(3/30). No validation tuning or best-epoch/recipe/method rule.

## Numerical checks and execution

Test matched ridge geometry/regularization, constrained-map regression against
explicit normal equations, closure and readout exception, output projection
timing, frozen-BN buffers with affine gradients and active dropout, exact
completed-epoch interrupted resume, and passive loss recording. Check tracked
variables, gradients of all four components and optimizer updates on discarded
CUDA clones before scientific runs. Freeze source/config/protocol/input hashes.
Use the shared GPU lock, a new local STOP, completed-epoch checkpoints, bounded
Windows I/O retry and temporary keep-awake. Consolidate tables/plots into one
report and preserve raw records in one verified ZIP; raw run paths stay local.
Report failures and negative outcomes accurately. No test loader or test arrays.

## Measurements

Pending; outputs belong in the consolidated tables and REPORT.md.

## Interpretation limits

These are controlled diagnostic interventions within this model/data/seed/repair
protocol. BN and readout effects need not be additive or universal. Three parent
seeds, reused controls and explored validation do not establish population-wide
mechanisms, novel methods or a validated deployment policy. Any future method
rule must use FIT/CHECK and be proposed to the user before use.
