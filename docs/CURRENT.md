# Current research state

Updated 2026-11-29. For the human summary start with [README](../README.md).
This is the operational entry point for coding agents. Use the existing CUDA venv;
read detailed records only when relevant.

## Active queue

E0 completed 378/378 rows at 13:05 Europe/Warsaw; its audit passed 756 artifact,
48 source and 35 input hashes. **E1 completed; E2 is running; E3 follows.** Verify the
files below before reporting activity; these statements are a dated snapshot.

- [Worker state](../results/go_no_go/state.json), [queue state](../results/go_no_go/night_queue_state.json), [queue log](../results/go_no_go/recovery_queue.log).
- Phase logs: results/go_no_go/E2_resilient.log and E2_resilient.err, then E3.
  Do not start another queue while the worker is active.
- [Scientific protocol](../results/go_no_go/PROTOCOL_go_no_go.md), [implementation addendum](../results/go_no_go/PROTOCOL_E1_E2_E3.md).
  Numerical sources/configurations are hash-frozen; add new modules.
- [Failures and recovery](../results/go_no_go/DEVIATIONS.md). Original queue stopped
  at 05:58 after 99 E0 rows on a Windows sharing error; recovery resumed at 12:20.
  The separate I/O adapter retries identical writes without changing numerics.
- Initial compute estimate: results/go_no_go/compute_estimate.json (~26.2 hours,
  including lower-priority reserves). Stop for review before exceeding about 2x.
  Respect local STOP. Label axis and PHM Track B are not queued.

## Result and next decision

[Closed E0 report](../results/go_no_go/E0_COMPLETED.md): zero-repair 50% removal/site
passes GO, direct-minus-GRAIL+proj means +37.67 pp CIFAR / +69.17 pp EuroSAT,
6/6 positive parent pairs. After 3 epochs: -2.33 pp / +0.73 pp respectively.
Do not present the zero-repair result as a persistent adaptation advantage.

E1 completed360rows; its audit passed720artifact hashes. Its gate is NOT-GO:
S6 minus best baseline S4 is +2.93pp CIFAR /-1.03pp EuroSAT,4/6positive pairs.
E2/E3 therefore use S1. The already available exact3epoch comparisons fail E2's
gate, so the mechanical verdict is PIVOT-WEAK; long-budget outcomes remain open.
E1 is exported as E1_COMPLETED.csv and E1_records.zip, with703exact JSON records.
Use scripts/archive_go_no_go.py verify/restore E1 before resuming a clone.
S5 is the user-approved Taylor-FO: identity gates, teacher-argmax CE on FIT,
mean squared four-component grouped minibatch gradient. All six parents passed
nonzero/nonconstant checks; stop if more than 10% of unit scores are numerically
zero. Definitions/evidence: protocol and additional_checks.json.
E2 tests longer persistence/scratch; E3 tests LR rewinding. Final interpretation is pending.
[Plan](PLAN_IJCNN2027.md). Final scientific/publication decisions belong to the user.

## Evidence to consult when relevant

- [Portfolio review and experiment index](RESEARCH_STATUS.md): alternatives, earlier controls and test-access correction.
- [CIFAR severity and saved-logit analysis](../results/cifar_grouping_severity/REPORT.md): 18 completed trajectories; accuracy and CE severity interactions disagree.
- [Grouping repair](../results/grouping_repair_curve/INTERPRETATION.md), [component selection](../results/component_selection_study/INTERPRETATION.md), [compact scratch](../results/compact_scratch_study/INTERPRETATION.md).
- [Mathematics](HAMILTON_GROUPING_MATH.md), [recovery-cost analysis](../results/repair_cost_analysis/REPORT.md).
- [New compensation draft](../paper/compensation/draft.pdf): six pages, two figures, four tables,12canonical citations; completed E0 only. Longer repair/selection conclusions remain open. [Build details and preserved grouping draft](../paper/README.md).
- [Critical grouping-draft review](PAPER_CRITICAL_REVIEW_2026-11-28.md): the previous six-page/25-citation version remains a checkpoint. Basic research is an acceptable goal.

Cleanup2026-11-29 removed7unregistered/unreferenced obsolete launchers,
18empty closed-study stderr files and19old pytest fixture directories.
Numerical sources, results, real failure logs, data, checkpoints and live locks
are retained. Detailed local removal manifest: .cache/repo_cleanup_manifest.json.

## Stable rules

Read [PROJECT](../PROJECT.md), [LITERATURE](../LITERATURE.md), [AGENTS](../AGENTS.md)
before code; cite canonical keys in references.bib. Current grouping models have
no test predictions, but earlier Paper A used both tests including the same
EuroSAT split. Do not call those datasets globally unopened. This pilot forbids
new test access. Preserve checkpoints, result paths and frozen sources.
Historical launch records do not authorize rerunning completed work.
