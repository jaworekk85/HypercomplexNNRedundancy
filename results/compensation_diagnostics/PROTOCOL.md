# Follow-up compensation diagnostics D1--D4

Prospective diagnostic extension, 2026-11-30. No GO gates. No new test access.
The user approved varying only C_direct ridge; GRAIL remains at alpha=0.001.
Validation is explored and is used for reporting, never lambda selection.
Fitting uses the existing 500 FIT images without labels; repair uses the existing
training images/labels. CHECK may inform a future proposed rule but no rule is
chosen here. All three original parent seeds (2026--2028), both datasets.
Old E0--E3 sources/configurations/artifacts remain immutable.

## Mathematical definition and hypotheses

Each local fit is a float64 direct linear solve, not iterative optimization:

    (G + lambda I) delta = B - G W_ref;
    W = W_ref + delta; lambda = alpha mean(diag G).

The original center W_ref is that site's GRAIL+Hamilton-projection weight,
computed with GRAIL alpha=0.001. It is a penalty center, not merely an optimizer
initialization. The original solver checks relative normal-equation residual
<=1e-8 and a feasible-reference objective bound. No convergence iteration is
involved. The complete multilayer procedure is sequential, shallow to deep:
each subsequent Gram is recollected using the already changed prefix, against
fixed original-parent pre-BN targets. This is not a joint closed-form network fit.

For the requested zero-center control, replace W_ref in the same local solver
by zero; keep initial GRAIL model, target definition, site order and other
parameters unchanged. In the final real readout only weights are fitted;
bias remains unchanged in both centered and zero-centered cases.
Report all outcomes; large cancelling weights and instability are hypotheses.

## Prespecified diagnostics

D1: Load existing zero-epoch logits only. Report absolute validation accuracy
and CE for all seven E0 methods at 25/50/75%, per seed and equal-seed mean.
Verify artifact hashes, recompute CE in float64 and compare original metrics.
No inference, fitting or training belongs to D1.

D2a: For every C_none native model, apply the exact component-blocked Hamilton
projector used by GRAIL+proj to each already-Hamilton convolution consumer.
Use float64 projection as in the original fitting path. Require maximum
coefficient/expanded-weight change <=1e-12 and identical validation logits.
Real readout is explicitly outside Hamilton projection.
D2b: For every seed/fraction where native GRAIL+proj accuracy is below C_none,
reconstruct the original float64 GRAIL merge, verifying exact native weights.
Starting from GRAIL-dense, project each of the five convolution consumers
individually, and cumulative shallow-to-deep prefixes. Full projection must
reproduce archived GRAIL+proj logits. Report dense baseline and interactions;
do not assume drops have a unique additive site attribution.

D3a: At 50/75% removal, collect the actual ridge Gram at all six sequential
fits; report extreme eigenvalues and condition number of G+lambda I, plus
expanded-real Frobenius norm and max absolute weight for C_direct, full parent,
and same-size retained parent block. Verify exact native C_direct replay.
D3b: For C_direct, GRAIL+proj and C_none, report normal inference, batch-stat BN,
training augmentation, and their combination on validation. BN train mode
changes only BN layers, with dropout disabled. Clone models for every condition;
never reuse validation-updated BN buffers for training. Validation batch size
128, fixed order, final partial batch included. Use the existing crop/flip
training augmentation and reset dedicated generator to seed+90000 for pairing.
D3c: Historical files contain epoch-average loss, not iteration traces. Replay
first epochs with a passive CE recorder every 10 iterations; label as replay.
For the 3-epoch schedule, replay all 3 epochs and verify final model/logits
against E0. For the 30-epoch schedule, retain horizon 30 but stop after epoch 1;
compare first-epoch metrics to E2. Do not substitute a 1-epoch cosine schedule.
Record all replay failures and do not describe inexact traces as historical.

D4: alpha={0.001,0.01,0.1,1,10} times mean Gram diagonal, 50/75%, both
datasets, all 3 seeds, separately scheduled FT-low budgets 0/3/30. Vary direct
ridge only; GRAIL alpha and penalty-center weights remain 0.001. Reuse original
alpha=0.001 results only after exact native replay. Add zero-center controls
alpha={0.1,1}, same datasets/fractions/seeds, budgets 0/30. Save complete
0-versus-30 curves, per seed and means, no best-lambda ranking or selection.
Any final lambda rule must use FIT/CHECK only and be proposed to the user first.

Optional D5 is not in the required queue; prioritize required diagnostics before
the December 3 deadline. No additional dataset or test predictions are allowed.

## Execution and audit

Run tests and discarded-clone parameter/gradient/update checks, then freeze
source, configuration, protocol and original input hashes in protocol.json
before scientific diagnostics. Preserve existing training loop and numerical
solvers via narrowly scoped runtime adapters in new modules. A new checkpoint
per complete cosine budget supports completed-epoch resume. Record versions,
RNG seeds, successful/attempted updates, wall time and provenance. Local STOP
halts the queue. Release the temporary Windows keep-awake request on exit.
Raw run records/checkpoints stay local; human outputs are consolidated CSVs,
one report and plots. No hundreds of routine Markdown records.

## Measurements

Pending execution. Results belong to CSV/report outputs, not these hypotheses.

## Interpretation limits

Local ridge conditioning, BN shifts and repair losses can suggest mechanisms;
they do not alone prove a causal explanation for full-network adaptation.
GRAIL-dense has a different real parameter count. Earlier research accessed
both official test datasets; this extension forbids any additional test access.
