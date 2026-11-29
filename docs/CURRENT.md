# Current research state

Updated: 2026-11-29. Start here; use the linked reports for evidence.
The original overnight queue FAILED at05:58Europe/Warsaw after99/378 E0 rows:
WinError5 during atomic replacement of state.json. E1--E3 did not start and the
GPU was idle until the user returned. Recovery preserves frozen numerical
sources/conditions and adds a separately registered, tested Windows sharing retry.
The serial E0/E1/E2/E3 queue resumed at12:20Europe/Warsaw from completed artifacts;
new E0 results and active CUDA utilization were verified after launch. Check
`results/go_no_go/state.json`, `night_queue_state.json`, `recovery_queue.log`,
`E0_resilient.log` and `launch_recovery_queue.json` before reporting activity.
Current grouping models have no
test predictions; earlier project studies evaluated both datasets' test sets.

## Active: compensation go/no-go pilot v2

E0 completed all378rows at13:05Europe/Warsaw on2026-11-29; its final audit
passed756checkpoint/logit hashes,48source hashes and35input hashes. E1 then
started automatically. [Closed E0 record](../results/go_no_go/E0_COMPLETED.md).
The zero-repair50% gate is GO (mean direct-minus-projection +37.67pp CIFAR,
+69.17pp EuroSAT,6/6positive parent pairs). This is not the overall pilot verdict:
selection and survival after repair remain pending in E1/E2/E3.

Recovery preflight verified original E0/follow-up definitions,99 completed
model/logit pairs and cached native checkpoint hashes. Four operational tests
pass, including real Windows reader blocking/release, bounded persistent error
propagation and exclusion of other studies. Original error logs remain intact.
See `recovery_preflight.json`, `recovery_io_protocol.json` and DEVIATIONS.md.

The user-provided brief is registered in
[PROTOCOL_go_no_go.md](../results/go_no_go/PROTOCOL_go_no_go.md), with hashes in
[protocol.json](../results/go_no_go/protocol.json). E0 compares seven whole-unit
compensation conditions with identical masks, three removal fractions and
separate 0/1/3-epoch repair budgets. No new test access or literature search.
Preparation passed ten CPU tests, six compact CUDA gradient/update checks,
and official GRAIL class verification on actual real CNN6 FIT images (maximum
relative merged-weight difference about1.74e-14).

S5 was explicitly clarified by the user before freeze: Taylor-FO grouped gate
gradients, CE against frozen-teacher argmax, identity gates. Stop if more than10%
of unit scores are numerically zero; see the protocol for numerical thresholds.
The first scientific subset (EuroSAT seed2026,50%,21rows) passed in165seconds,
including exact checkpoint/logit reload checks. Initial post-smoke estimate:
E0 about45--90minutes; full-pilot reserved allocated time about26.2hours including
lower-priority work. Stop for review before exceeding about twice the initial
total. E1--E3 numerical implementations are frozen separately; eighteen technical
tests pass, including candidate moments, explicit S6 solves, matching the original
trainer, exact resume and LR-rewind schedule. Their scientific outcomes remain
pending. S4 repeats the existing disjoint pair selector on surviving units above
50%; S7 executes the official Wanda row formula and sums four component scores.
See [phase addendum](../results/go_no_go/PROTOCOL_E1_E2_E3.md) and
`followup_protocol.json`. Final scientific choice belongs to the user.

Overnight order: finish378E0 rows,360E1 rows,378E2 rows including separate50epoch
scratch,72E3 rows. Exact-condition reuse is marked and not counted as extra GPU
work or independent replication. E2/E3 wait for E1's mask decision. Lower-priority
label-axis/PHM Track B remain unqueued. The transient keep-awake helper, if active,
prevents automatic system sleep without changing the power plan; display may turn off.

## Portfolio review: reopen the paper's central question

The user requested a broad review beyond component reassembly. The
[cross-line assessment](RESEARCH_STATUS.md#cross-line-portfolio-review-2026-11-29)
indexes 112 result documents / 62 study-family directories and cross-checks
selected gains against saved JSON. These are not independent-study counts.
Recommended lead: joint whole-unit selection and structure-preserving compensation;
strongest alternatives are fair Q/real/PHM allocation and adaptation-resource limits.
Existing compensation has repeatable fixed-size benefits; standard LS and folding
are prior art, so a distinct selection/geometry question still needs validation.
Keep the grouping draft as a checkpoint and its controls as supporting evidence.
No new pilot, training grid or manuscript rewrite was launched by this review.

Test-history correction: `results/paper_a_final` evaluated 333 checkpoints,
including the same EuroSAT prepared split used later. Global statements that
the test was unopened were incorrect. Any new evaluation must disclose prior
access; it can be reported transparently but cannot be called a first blind test.

## Completed: fixed-site CIFAR compression severity

All 18 models completed 2026-11-29 at 00:47:35 Europe/Warsaw; worker exited.
Final audit passed 453 frozen source/input hashes and 180 snapshot artifact hashes.
[Report and interpretation](../results/cifar_grouping_severity/REPORT.md),
[protocol](../results/cifar_grouping_severity/protocol.json),
[audit](../results/cifar_grouping_severity/completion_audit.json),
[state](../results/cifar_grouping_severity/state.json).

Three parent seeds, original/role-preserving/free assignments, same sites0/7/8,
nested FIT-only masks and matched30epoch repair. Actual compact sizes233434/157114
real trainables (14.05%/42.15% savings); old two-site14.48% is historical context.
Final mean accuracy intact/role/free: mild91.50/89.97/89.93%; strong89.13/87.83/87.90%.
Accuracy gaps do not increase on average: role1.53to1.30pp, free1.57to1.23pp.
However role-free CE-gap interaction is positive in all three seeds (mean+0.031982);
role-preserving CE interaction is inconsistent. The result is metric-dependent,
not a universally null severity effect, equivalence or learned-semantics result.

Saved-logit follow-up is complete: 18 metric/hash replays and eight numerical
tests passed, with no new forward pass. Standard temperature scaling fit on
500 CHECK images and evaluated on separate explored validation reduces the
role-free CE severity interaction from +0.031982 to +0.010821; signs then differ
across seeds. The strong mixed-versus-intact CE gap persists; much of the
interaction change reflects the larger calibration benefit for intact mild models.
[Analysis and figure](../results/cifar_grouping_severity/REPORT.md#saved-logit-explanation-of-the-accuracyce-disagreement-2026-11-29).

Preflight passed26CPUtests, full-architecture CUDA variable/four-component
update audits and three parent metric replays. Sources/config were uncommitted
at launch; frozen hashes identify them. Logs and launch details are in
[launch.json](../results/cifar_grouping_severity/launch.json). No follow-up queued.

## Decision and next action

Continue research before treating the six-page draft as a submission candidate.
The [critical review](PAPER_CRITICAL_REVIEW_2026-11-28.md) finds the central
contribution insufficiently resolved despite good technical checks. This is an
agent assessment, not independent human review or a conference decision.
Basic/explanatory research is a valid goal; a new pruning method is not required.

The broader portfolio assessment supersedes a plan focused only on refining
grouping. Next specify the smallest falsifiable selection/compensation pilot
and strong controls using existing parents, or choose the fair-PHM alternative.
See the [active plan](PLAN_IJCNN2027.md). The review is not a declaration that
an old direction is already submission-ready.

The review checked 42 initial checkpoint signatures: within each setting the
variants share the same compact trainable parameterization. Source grouping
changes initialization; fixed-teacher-feature restrictions are a different claim.
Also 24/36 component-search starts improved in the last budgeted round; the
negative search result does not establish convergence. Mixed candidates were
evaluated. [Diagnostics](../results/paper_contribution_review_2026_11_28/diagnostics.json).

## Completed review-response work

| Study | Evidence and limit |
|---|---|
| Fixed-set 30-epoch repair, 18 models | [Interpretation](../results/grouping_repair_curve/INTERPRETATION.md). CIFAR intact/mixed accuracy gap narrows to 0.33 pp; CE slightly favors mixed. EuroSAT gaps remain about 2 pp. |
| Whole-unit versus component selection, 18 models | [Interpretation](../results/component_selection_study/INTERPRETATION.md). Same actual architecture and repair; no consistent component-selection gain. Bounded search, not an optimality result. |
| Exact compact scratch, 6 models | [Interpretation](../results/compact_scratch_study/INTERPRETATION.md). Fixed-final means 90.70% CIFAR / 96.27% EuroSAT; secondary validation-selected endpoints are separate. Recipes and total training costs differ from inheritance. |
| Mathematics and recovery analysis | [Checked note](HAMILTON_GROUPING_MATH.md), [recovery report](../results/repair_cost_analysis/REPORT.md). Explanatory symmetries/bounds and saved-trajectory analysis, without a novelty claim. |

Completion audits and protocols remain beside each report. Earlier studies,
failed checks and negative pilots are indexed in [RESEARCH_STATUS.md](RESEARCH_STATUS.md).
No registered numerical source/configuration was changed by the documentation cleanup.

## Manuscript and navigation

The [PDF](../paper/draft.pdf) has six Letter pages including references,
three printed tables, two figures and 25 canonical citations. The
[contribution matrix](PAPER_CONTRIBUTION_2026-11-28.md) records claims and
counterevidence; the later critical review supersedes its readiness assessment.
Build details: [paper/README.md](../paper/README.md). Human scientific review
and a frozen evaluation/split-access audit remain before any final test.

- [Scientific scope](../PROJECT.md), [literature](../LITERATURE.md), [canonical bibliography](../references.bib)
- [Experiment index and review follow-up](RESEARCH_STATUS.md)
- [Conference/journal strategy](PUBLICATION_STRATEGY.md)
- [Agent rules](../AGENTS.md)

## Operational rules

Use `.venv-cuda/Scripts/python.exe`; preserve registered versions, data,
checkpoints, split indices and result paths. Check the relevant `state.json`,
latest log and process state before reporting activity or resuming a run.
Historical protocols and launch records document past work; they do not
schedule duplicate runs. The old root queue launchers have been removed.
