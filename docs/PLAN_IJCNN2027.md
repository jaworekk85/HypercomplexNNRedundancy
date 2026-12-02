# Plan toward IJCNN 2027

Updated 2026-12-02. [Human summary](../README.md), [operational state](CURRENT.md).

## Current question

**Decision December1: analysis paper.** Primary thesis: zero-shot functional
recovery and repairability are distinct, inversely related in tested settings.
Characterize scope and failures honestly. In-family versus post-fit projection
is secondary. No further mechanism diagnostics.

**Now: real-valued CNN6 control**, [preregistered protocol](../results/real_valued_control/PROTOCOL.md).
Both datasets,3existing real parents each, exact QNN compact budgets at25/50/75%,
four prespecified methods,0/30epochs,normal/frozen BN,validation only. Report
ordering reversals and within-setting rank association; avoid mathematical
coupling from correlating initial accuracy with improvement over itself.

**After completion:** propose ONE primary confirmatory hypothesis/protocol,
about10new parent seeds per dataset, evaluated once on untouched CIFAR-10.1and
oneunused dataset, with paired bootstrap CIs. Prior exposure audit and exact
pairing/endpoints must be specified. Await user review/approval before any run.

**B1--B3 completed December1 at10:10Europe/Warsaw, before the December3 deadline.**
[Protocol](../results/structure_repair_diagnostics/PROTOCOL.md), [complete inline results](../results/structure_repair_diagnostics/REPORT.md).
Matched structure-handling pairs at0epochs,25/50/75%; A6 BN/augmentation probes
and first-epoch loss spikes; frozen-BN repair versus matched normal controls
for5methods,50/75%,both datasets,3seeds,3/30epochs. One fixed recipe; BN affine
parameters train, running buffers fixed, dropout active. Missing normal controls
are computed, exact existing controls reused. No GO gates, test access or tuning.
Both audits passed, including all240B3endpoints and fixed-BN checks. In-family
output fitting beats fit/project in5/6native setting means. Frozen BN improves
full direct30epoch accuracy but does not close its deficit; effects are mixed
across methods. Next assess a supported paper claim with the user. No new run
or deployment rule is automatically selected.

**A1--A6 completed November30 at23:51Europe/Warsaw, before the December2 deadline.**
[Protocol](../results/attribution_ablation/PROTOCOL.md). Full2x2x2 objective x
structure-handling x fitting-input cube at0epochs,25/50/75%,both datasets,3seeds;
parent validation baselines; numerical BN/augmentation deltas and complete
first-epoch loss spikes; sites0--4direct plus plain readout at0/30epochs.
No GO gates or test access. Preserve all prior evidence and fixed alpha0.001;
any site/lambda rule needs FIT/CHECK and prior user review. Report interactions
and regularization/capacity limitations, not pure loss-function causality.
Both audits passed. The readout ablation improves30epoch accuracy in12/12paired
cases while lowering native mean accuracy; BN sensitivity and sequential fitting
also matter in the measured protocol. Next assess a supported central claim with
the user. No new experiment or FIT/CHECK method rule is automatically queued.

**D1--D4 completed November30 at05:34Europe/Warsaw, before the December3 deadline.** No new GO gates;
validation reporting only, fitting on FIT and repair on the original training
split. [Protocol](../results/compensation_diagnostics/PROTOCOL.md).
D1 reuses existing logits; D2 checks exact projection and localizes projection
drops; D3 measures conditioning, BN/augmentation sensitivity and replayed early
losses; D4 reports every ridge alpha at0/3/30epochs. GRAIL remains0.001; direct
ridge also gets the requested zero-center alpha0.1/1 controls at0/30epochs.
Report negatives. Any final lambda rule requires FIT/CHECK and prior user review.
Optional shrinkage D5 is outside the current required queue.
All228D4endpoints and final audit passed. Stronger ridge improves repair while
usually reducing native accuracy; none of the prescribed settings exceeds the
fixed projection baseline's30epoch mean in the four dataset/removal regimes.
Next synthesize the evidence and assess the manuscript claim with the user.
No additional experiment is automatically queued.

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
[final report](../results/go_no_go/REPORT_go_no_go.md). D1--D4 is a separate extension.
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
