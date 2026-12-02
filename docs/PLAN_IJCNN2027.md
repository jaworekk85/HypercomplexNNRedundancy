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

Priority extension authorized December 2 (GPU resumed):
[Q-ResNet-20 and real A6 protocol](../results/repair_replication/PROTOCOL.md).
Three existing CIFAR Q-ResNet parents, half internal-unit removal, removal-only /
GRAIL+proj / direct / A6, budgets 0 and 30, normal-BN FT-low. Then six real-CNN6
A6 trajectories at the existing 19,098-parameter budget, CIFAR and EuroSAT.
Target January 8, 2027; idea cutoff January 10. Only propose a confirmatory
architecture extension if the exploratory evidence warrants it; never freeze
or open protected data automatically. Log all outcomes in IDEAS.md.

1. **Complete:** [real-valued control](../results/real_valued_control/REPORT.md),
   including all endpoints and both audits. Medium/strong compression reverses
   the primary ranking in both BN recipes; mild/frozen BN is an exception.
2. **DRAFT:** [confirmatory protocol](CONFIRMATORY_PROTOCOL_PROPOSAL.md), with
   approved H1IUT, fixed H1->H2sequence, SVHN recipe/arm-quality gate and
   CIFAR-10.1v6as replication under mild shift. No freeze or protected-data
   download/loading before approval of the frozen version after10January2027.
   Proposed H3 adds A6/removal-only superiority at0epochs and non-inferiority
   after30epochs (1ppmargin), gated by H1->H2->H3. Review its exact IUT rule
   before the future freeze; no confirmatory training is authorized now.
3. Until that cutoff, explore CIFAR-10/EuroSAT validation only and log every new
   idea, result and paper-space comparison with B1 in [IDEAS](../IDEAS.md).
   No new mechanism diagnostics unless requested. After cutoff, review secondary
   hypotheses, approve/freeze the complete protocol and run it once, reporting
   any outcome including invalid SVHN and negative hypotheses.
4. **Current draft built:** [five-page draft](../paper/draft.pdf), with QNN evidence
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
