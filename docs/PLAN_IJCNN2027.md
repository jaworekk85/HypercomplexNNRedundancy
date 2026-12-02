# Plan toward IJCNN 2027

Updated 2026-12-02. [Summary](../README.md), [live state](CURRENT.md),
[completed evidence](RESEARCH_STATUS.md).

## Current question

When does better zero-shot functional recovery fail to predict better
fixed-budget repair in compressed QNNs? Ranking reversals are the working
finding to confirm, not evidence of universal inverse dependence.
Fitting inside the Hamilton family versus projecting after fitting is secondary.
Real CNNs are a generality control; QNNs remain the main object of the paper.

## Next steps, in order

1. Finish the [real-valued control](../results/real_valued_control/PROTOCOL.md).
   Verify numerical/reporting audits, report all 0/30-epoch pairwise rankings
   for both BN recipes, and distinguish shared zero-epoch artifacts from
   independent parent seeds. No further mechanism diagnostics.
2. Write a confirmatory proposal for ONE primary hypothesis: about ten new
   parent seeds per dataset, CIFAR-10.1 and one unused dataset, paired bootstrap
   confidence intervals. Specify the method pair, compression budget, repair,
   evaluation endpoint, resampling unit, failures and once-only data access.
   Audit prior exposure using metadata only. Propose it to the user before
   any confirmatory parent training or evaluation.
3. Run only the approved, frozen comparison. Retain all outcomes; do not
   choose methods, lambdas, recipes or checkpoints on final evaluation data.
4. Rewrite the analysis paper around the supported finding, with QNN evidence
   primary and the real control defining scope. Include B1, negative results,
   costs, limitations and accurate AI disclosure. Check canonical citations,
   mathematics and the built PDF, then obtain human scientific review.

## Boundaries

E0-E3, D1-D4, A1-A6 and B1-B3 are complete. Historical GO/NOT-GO gates remain
in the [pilot report](../results/go_no_go/REPORT_go_no_go.md); they do not choose
new runs or make either manuscript submission-ready. Optional D5 and broader
algebra/PHM searches are not queued. No Hamilton-versus-random-algebra grid.

The compensation draft still contains E0 only; the grouping draft is an older
checkpoint. Both need deliberate revision. Earlier studies used both official
tests; a new freeze cannot make those evaluations blind. No novelty, performance
gain or acceptance probability follows from completed engineering checks.
[Conference/journal strategy](PUBLICATION_STRATEGY.md).
