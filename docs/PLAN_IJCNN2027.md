# Plan toward IJCNN 2027

Updated 2026-12-03. [Summary](../README.md), [live state](CURRENT.md),
[completed evidence](RESEARCH_STATUS.md).

## Current question

When does better zero-shot functional recovery fail to predict better
fixed-budget repair in compressed QNNs? Ranking reversals are the working
finding to confirm, not evidence of universal inverse dependence.
Fitting inside the Hamilton family versus projecting after fitting is secondary.
Real CNNs are a generality control; QNNs remain the main object of the paper.

## Next steps, in order

**Completed December 3:** [Q-ResNet-20 and real A6 extension](../results/repair_replication/REPORT.md),
all 18 native/18 repaired conditions with both audits. The mean reversal extends
to Q-ResNet but direct beats removal in one parent. A6 mitigates the deficit
without uniformly beating removal. Results are included in the draft and IDEAS.
December 3 proposal: Q-ResNet may enter ONLY H3, never the H1 conjunction or H2.
DRAFT v4 specifies ten new CIFAR parents, final200 selection and CIFAR-10.1 H3
endpoints only, adding two H3 bounds if approved. No ResNet B1a/H2 or SVHN arm.
Do not silently activate it or run more experiments. January 10 cutoff unchanged.

1. **Complete:** [real-valued control](../results/real_valued_control/REPORT.md),
   including all endpoints and both audits. Medium/strong compression reverses
   the primary ranking in both BN recipes; mild/frozen BN is an exception.
2. **DRAFT:** [confirmatory protocol](CONFIRMATORY_PROTOCOL_PROPOSAL.md), with
   approved H1IUT, revised H1->H3->H2sequence, SVHN recipe/arm-quality gate and
   CIFAR-10.1v6as replication under mild shift. No freeze or protected-data
   download/loading before approval of the frozen version after10January2027.
   Proposed H3 adds A6/removal-only superiority at0epochs and non-inferiority
   after30epochs (1ppmargin), tested after H1 and before H2. The optional
   ResNet extension is H3-only; the base H1/H2 scope stays CNN6. Review its IUT rule
   before the future freeze; no confirmatory training is authorized now.
3. Until that cutoff, explore CIFAR-10/EuroSAT validation only and log every new
   idea, result and paper-space comparison with B1 in [IDEAS](../IDEAS.md).
   No new mechanism diagnostics unless requested. After cutoff, review secondary
   hypotheses, approve/freeze the complete protocol and run it once, reporting
   any outcome including invalid SVHN and negative hypotheses.
4. **Current draft built:** [six-page draft](../paper/draft.pdf), with QNN evidence
   primary and the real control defining scope. Include B1, negative results,
   costs, limitations and accurate AI disclosure. Check canonical citations,
   mathematics and the built PDF, then obtain human scientific review.

## Boundaries

E0-E3, D1-D4, A1-A6, B1-B3 and the real control are complete. Historical GO/NOT-GO gates remain
in the [pilot report](../results/go_no_go/REPORT_go_no_go.md); they do not choose
new runs or make either manuscript submission-ready. Optional D5 and broader
algebra/PHM searches are not queued. No Hamilton-versus-random-algebra grid.

The working tree contains one active manuscript. Earlier drafts are retained
in Git history. Earlier studies used both official
tests; a new freeze cannot make those evaluations blind. No novelty, performance
gain or acceptance probability follows from completed engineering checks.
[Conference/journal strategy](PUBLICATION_STRATEGY.md).
