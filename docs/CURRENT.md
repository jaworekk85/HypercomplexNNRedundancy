# Current research state

Updated: 2026-11-28. Start here; use the linked reports for evidence.
No training is active and no new experiment is queued. Official test remains unopened.

## Decision and next action

Continue research before treating the six-page draft as a submission candidate.
The [critical review](PAPER_CRITICAL_REVIEW_2026-11-28.md) finds the central
contribution insufficiently resolved despite good technical checks. This is an
agent assessment, not independent human review or a conference decision.
Basic/explanatory research is a valid goal; a new pruning method is not required.

Next formulate two or three falsifiable hypotheses about learned organization
or adaptation, compare them with prior work and existing evidence, and select
the smallest discriminating pilot under a new checked protocol. See the
[active plan](PLAN_IJCNN2027.md). Completed experiments do not close research.
Do not launch another grid or open test merely to finish the old checklist.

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
