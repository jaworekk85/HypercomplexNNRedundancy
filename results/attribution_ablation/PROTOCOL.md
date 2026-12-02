# Attribution ablation A1--A6

Prospective diagnostic extension, November30, deadline December2. No GO gates,
no new test access, no validation selection. All endpoints are explored validation;
FIT (500 images, no labels) fits weights, CHECK (500 images, no labels) measures
consumer-output error. A6 repair uses the original training split/labels.
Parent seeds2026/2027/2028, CIFAR and EuroSAT; identical S1 whole-unit masks.
Preserve all original E0--E3 and D1--D4 numerical sources and results.

## Questions and fixed definitions

Factorial table: objective {activation reconstruction, consumer-output fit}
x consumer structure {dense real, Hamilton}
x fit inputs {original parent's retained activations, actual compressed prefix}.
Eight cells, all at0epochs, removal25/50/75% per site, both datasets and3seeds.
The original activation/dense and activation/+proj parent-input cells are GRAIL
references; original output/Hamilton/sequential is C_direct. Reuse only after
exact replay. A1 adds output/dense/sequential. A2 adds both activation/sequential
cells. A3 adds output/Hamilton/parent-input. Add output/dense/parent-input to
complete the cube. Report per-seed and equal-seed means, absolute validation
accuracy/CE, CHECK pooled and per-site consumer-output MSE, real parameter counts.

"Hamilton" means constrained output fitting for output-objective cells, and
post-merge Hamilton projection for activation-objective cells. These operations
are explicitly different structure-handling procedures. Five convolution
consumers vary; the first convolution stays quaternion and final readout real.
Dense models are reference capacity controls, not equal-parameter competitors.

Output fitting minimizes fixed original-parent pre-BN output error. Each local
float64 solve has ridge alpha0.001 times mean Gram diagonal. The common output
penalty reference is the original nonsequential GRAIL+projection weight, expanded
to real weights for dense cells. This holds the feasible center fixed across the
structure/sequential axes. Hamilton coefficient norm versus expanded real norm
has factor4; its Gram-diagonal normalization carries the same factor, yielding
matched effective output penalties. Readout bias remains fixed.

Parent-input output fitting uses retained original input channels independently
at every site. Sequential fitting uses the current compact network's actual
consumer inputs after all previous fits, against the same fixed parent outputs.
Both evaluate the resulting physically compact network on validation and CHECK.

Activation fitting reconstructs all original parent consumer-input channels from
the retained/current compact input features, pointwise over spatial positions.
The ridge map is centered at zero with the original GRAIL convention
lambda=alpha*(mean retained/current Gram diagonal+1e-12). Fold its matrix into
the original parent's outgoing consumer (restricted next output rows); apply
the original float64 Hamilton projection only in +proj cells, before float32
storage. The sequential target remains the original parent activation, not
an unavailable removed channel of the compact network.

This is a factorial comparison of operational procedures. Activation fitting
regularizes its reconstruction map around zero; output fitting regularizes its
consumer around GRAIL+projection. Different spaces/penalties belong to these
procedures, so do not claim a pure unregularized-loss causal effect. Report
interactions and fixed-input versus deployed CHECK errors; no single additive
contribution or universal quaternion advantage is presumed.

A4: six original uncompressed parents, per-seed validation accuracy/CE and equal
seed means. Parent-versus-itself CHECK error is zero by definition. Report once
per parent; removal fraction does not apply to the uncompressed model.

A5b: reuse all existing D3b measurements at50/75%. For C_direct, C_none and
GRAIL+proj report accuracy changes in percentage points versus normal inference
under training augmentation alone, batch-stat BN alone, and their combination;
include absolute accuracies/CE and per-seed/mean tables. No new inference needed.
A5c: original loss sampling starts at iteration10, so it cannot supply the actual
first-iteration denominator or an all-iteration maximum. Replay only the first
epoch for original horizons3and30 with passive recording of EVERY training CE.
Initial loss is first training minibatch CE before its update; spike=max CE over
all minibatches divided by initial CE. Verify old first-epoch metrics and every
available original every10iteration loss bitwise. Preserve full cosine horizon,
AMP, BN/dropout, order/augmentation seeds; report per-seed values and mean ratios,
not a ratio of pooled means. This is measured replay, not reconstructed old logs.

A6: original alpha0.001 C_direct consumers0--4, plain-removal consumer5 (readout).
Equivalent construction: original C_direct native model, replace ONLY readout
weights/bias with original same-mask C_none readout. Verify all other parameters
and BN buffers are identical. At50/75%, both datasets, all3seeds, budgets0/30
with the unchanged separately scheduled FT-low recipe. Report original full
C_direct, plain removal and GRAIL+proj references at identical budgets; no new
method or site/lambda rule is selected. Any rule must use FIT/CHECK only and be
proposed to the user before use.

## Checks and reporting

Test matched ridge geometry, explicit regression references, independent versus
sequential inputs, nonsequential GRAIL equivalence, unchanged readout ablation
scope, and passive loss recording. Check tracked variables, four-component
gradients and optimizer updates on discarded CUDA clones before scientific runs.
Freeze configuration/protocol and source/input/environment hashes. Use the shared
GPU lock, new study-local STOP, completed-epoch resume, temporary keep-awake and
Windows I/O retry adapter. No original file is edited. Raw outputs stay local;
publish consolidated tables, one report, plots and a verified metadata archive.
Report negative/failed checks accurately. Distinguish hypotheses, observations
and interpretations; no novelty or performance claim follows from an ablation.

## Measurements

Pending. Results are saved in consolidated tables and REPORT.md.
