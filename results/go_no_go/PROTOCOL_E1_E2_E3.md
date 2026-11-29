# Implementation registration: E1/E2/E3 under unchanged v2 rules

This addendum pins previously unspecified implementation details, before those
phases run. Global thresholds, datasets, parents, endpoints and conditions remain
exactly those in PROTOCOL_go_no_go.md/protocol.json. E0 stays immutable.
The first E0 seed is already observed; no E1/E2/E3 model-quality outcome is used
to choose the numerical rules here. No novelty or performance claim.

## E1

All masks refer to original whole quaternion units. Each site's retained set is
sorted; deterministic ties favor lower unit index. S0 has three fixed random
draws, with seed+71000+draw*1000+site*100, nested across removal fractions.
S1 sums abs gamma, S2 is producer coefficient L2, S3 sums the four diagonal
energies of the actual consumer inputs (pooled input for the final real readout).
S5 is exactly the user-approved pseudo-label CE identity-gate definition in the
global protocol; its six-parent FIT-only checks and scores are already saved.

S4 reuses the existing full-real-map pair reconstruction score times outgoing
kernel energy and existing disjoint pair selector. It computes the same OLS
residual from sufficient statistics, verified against the existing raw fitter.
At75% a second surviving disjoint round is necessary; at25/50% the existing
single-round selector is unchanged. Rank-deficient four-dimensional pair fits
use minimum-norm least squares. A common position normalization does not alter
the within-site ranking.

S7 executes the pinned official ResNet18 Wanda row formula: sqrt of weighted
absolute kernel sums using FIT input-channel L2 scales, then sums four output
row scores per quaternion unit. This is an explicit whole-unit adaptation of
the official diagonal-Gram selector, not a full-Gram inverse selector.

S6 processes sites shallow to deep; future sites remain full width. For each
candidate removal, refit that consumer with the existing centered Hamilton
ridge equations on the first250FIT images. Its feasible center is GRAIL+proj
using ONLY those250images. Score original-parent consumer-output SSE on the
last250FIT images, select the smallest, break exact ties by victim index.
Earlier selected sites carry their inner-FIT direct fits. No CHECK/validation or
true labels enter selection. Cache unmodified raw patch sufficient statistics;
restrict the candidate columns, construct the Hamilton normal equations and
perform a fresh ridge solve for every candidate. This is brute-force refitting,
without inverse updates or a Schur-complement fast path. The final six masks
receive the same common C_direct refit on all500FIT images as every selector.
The moment restriction is tested against explicitly selected raw patches.

## E2/E3 training, pairing and reuse

Reuse the frozen epoch-resumable trainer through an audited AST adapter that
changes exactly its evaluation tuple to validation only. Optimizer, AMP,
augmentation, RNG recovery and updates are reused. A synthetic test verifies
bitwise equivalence to existing finetune and exact interruption/resume.
Every budget starts from the same native state with its own complete schedule;
do not use an intermediate epoch of a different-budget run as an endpoint.

FT-low uses the registered E0 recipe. Scratch uses source AdamW/LR endpoints,
weight decay, augmentation and epoch-wise cosine, with a complete schedule per
equal-epoch budget and a separate full50epoch run. Pair its order/augmentation
streams with repair (offsets80000/90000). The reusable trainer uses AMP on all
batches; historical source training used its FP32 first-update audit on the
first batch. This implementation detail is disclosed, not hidden as exact
bitwise reproduction of historical parent training. Scratch endpoints are final,
not historical minimum-validation checkpoints. Source training time is separate.

LR-rewind starts from compressed/compensated weights with a fresh optimizer.
Replay the original parent's epoch-wise LR schedule over its LAST N epochs:
lr(e)=min+(base-min)*(1+cos(pi*e/50))/2, e=50-N,...,49.
Do not rewind weights or restart a new N-epoch cosine. Test the schedule and
completed-checkpoint replay before use.

If E1 is GO, E2/E3 use S6; otherwise S1. Wait for complete E1. Reuse only exactly
identical E0/E1/E2 conditions, checking their checkpoint/logit hashes. Record
reuse explicitly with zero new GPU time, retaining physical counts and the
source artifact identity. Such rows are not independent replications.
E3 includes GRAIL+proj as well as the required direct/none comparison.

All phases retain the data-access guard. Stop on a failed numerical prerequisite,
source/input drift, user STOP or exceeding twice the initial post-smoke compute
estimate. Preserve completed epochs, failed logs and all previously valid runs.
Lower-priority label-axis and Track B work is not included in these runners;
it is pending, rather than silently substituted for required comparisons.
