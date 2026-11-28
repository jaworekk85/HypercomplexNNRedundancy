# Research plan toward IJCNN 2027

Updated: 2026-11-28. [Current state](CURRENT.md) is the operational entry point.

## Objective and decision

Develop a defensible contribution about representations, grouping or adaptation
in quaternion networks. A basic-research result is valid without a better pruning
algorithm. Novelty, significance and acceptance are not established by the number
of experiments or the existence of a six-page draft.

The [critical review](PAPER_CRITICAL_REVIEW_2026-11-28.md) recommends continued
research: the present evidence does not yet resolve a sufficiently distinctive
central question. Preserve the draft and completed studies as checkpoints.
Final test stays unopened while the research question is being selected.

## Next: select a discriminating hypothesis

1. Write two or three concrete competing explanations and their expected outcomes.
   Ground each in canonical literature and the existing controls.
2. Identify an observation that would distinguish them. Specify what a negative
   result would rule out; do not equate damage from perturbation with semantics.
3. Choose one small pilot and fair controls. Separate frozen-feature constraints,
   fully trainable model classes, initialization, BN/statistics and repair budget.
4. Check tracked variables, gradients, updates, source/input hashes, held-out
   splits and actual compact parameter counts; register a new protocol before
   numerical work. Do not modify frozen predecessors.
5. Assess the pilot against the stated hypotheses before authorizing expansion.

Unresolved directions to assess, not an experiment queue:

- Which grouping effects reflect learned organization beyond architectural and
  activation-statistics effects? Engage `Comminiello2024InductiveBiases` and
  `Smith2025FunctionalAlignment`; recovery alone does not identify information.
- Which initialization/adaptation mechanism explains different finite-budget
  outcomes within the same trainable compact architecture? Distinguish trajectory
  effects from attainable capacity and account for parent-training cost.
- Can a pre-repair criterion predict post-repair outcomes on held-out cases?
  Existing local projection and bounded-search results do not settle that link.

No Hamilton-versus-random-algebra grid, promised method novelty or automatic
extra seeds/compression ratios follows from this shortlist.

## Completed work and remaining confirmation

The [experiment index](RESEARCH_STATUS.md) consolidates the review responses:
30-epoch curves, component-versus-unit selection at the same physical size,
parent and exact-compact scratch baselines, checked mathematics and recovery
analysis. The [contribution matrix](PAPER_CONTRIBUTION_2026-11-28.md) records
the manuscript evidence; the subsequent critical review governs next decisions.

Once a credible submission claim is selected:

1. Fill only the robustness gaps that matter to that claim (seeds, draws,
   compression levels or an independent replication).
2. Freeze method, endpoint, comparison and reporting rules; audit prior split
   access. Evaluate official test without subsequent tuning against it.
3. Update the self-contained article, figures and limitations, verify bibliography
   and PDF, and obtain human scientific review. A frozen evaluation does not
   prohibit future research under a separate protocol.

A later journal extension, with TNNLS as an ambitious candidate, needs additional
scientific value and checked publisher requirements. See
[publication strategy](PUBLICATION_STRATEGY.md). It does not rescue a weak
conference claim or authorize parallel overlapping submissions.
