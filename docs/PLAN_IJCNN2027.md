# Plan toward IJCNN 2027

Updated 2026-11-30. [Human summary](../README.md), [operational state](CURRENT.md).

## Current question

Does fitting compensation directly inside the Hamilton family preserve more
useful behavior than unconstrained reconstruction followed by projection, and
how long does any benefit survive adaptation?

| Step | Purpose | Current position |
|---|---|---|
| E0 | Seven compensation methods; 25/50/75% unit removal/site; 0/1/3 repair epochs | Complete; zero-repair gate passed |
| E1 | Whole-unit selectors, including approved Taylor-FO and greedy direct refitting | Complete; gate NOT-GO |
| E2 | Separate 1/3/10/30-epoch repair budgets, compact scratch and full 50-epoch scratch | Complete; 3-epoch gate NOT-GO |
| E3 | At 75% removal, low-LR repair versus replay of the parent's last 10/30 LR epochs | Complete; negative direct-fit signs persist |

E1 determines the mask: S6 if its gate passes, otherwise S1. Parent seeds,
datasets and actual compact architecture sizes remain paired. Reuse only exactly
identical conditions, with explicit shared-artifact identity.

## How we decide

[The user's frozen protocol](../results/go_no_go/PROTOCOL_go_no_go.md) is the
authority for exact thresholds, endpoints and conditions. Do not adjust them
after outcomes. [Implementation addendum](../results/go_no_go/PROTOCOL_E1_E2_E3.md),
[deviations/failures](../results/go_no_go/DEVIATIONS.md).

- E0 GO and E2 GO: **PIVOT** toward the compensation topic.
- E0 GO and E2 NOT-GO: **PIVOT-WEAK**, a narrower adaptation-budget result.
- E0 NOT-GO: **STAY** is the mechanical verdict for the grouping checkpoint.
- Missing results: **PENDING**, not a negative finding. E1 adds selection evidence.

These are mechanical gates. The user decides the scientific/publication direction;
a fallback verdict does not make the grouping draft submission-ready.
Target: pilot decision by 14 December 2026. Initial reserve: about 26.2 allocated
hours including lower-priority work; stop for review before exceeding about 2x.
Label-axis and PHM relabeling are lower-priority, unqueued work.
No Hamilton-versus-random-algebra grid.

## After the experiments

The queue finished on29November at23:50Europe/Warsaw; all audits passed. The
mechanical verdict is PIVOT-WEAK. Start with the
[final report](../results/go_no_go/REPORT_go_no_go.md). No new training is queued.
The current compensation draft reports E0 only; revise it using completed E1–E3
before making a scientific/submission-readiness judgment.

Interpret paired results and actual costs, retaining negative outcomes. Select
one central claim before rewriting the six-page article. The
[portfolio review](RESEARCH_STATUS.md#cross-line-portfolio-review-2026-11-29)
retains other directions and controls; the grouping PDF remains a checkpoint.
Obtain human scientific review and verify final text/references/PDF.

The pilot uses FIT/CHECK/validation only. Earlier studies used both official tests;
disclose that history in later evaluation. A new freeze cannot make them a first
blind test. No novelty/performance claim without evidence.
[Conference/journal strategy](PUBLICATION_STRATEGY.md).
