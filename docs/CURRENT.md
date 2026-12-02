# Current research state

Updated 2026-12-02. For the human summary start with [README](../README.md).
This is the operational entry point for coding agents. Use the existing CUDA venv;
read detailed records only when relevant.

## Active real-valued control, resumed on battery

User resumed December2 at13:17Europe/Warsaw, on battery (91% at launch).
Worker36772 is active. All76source hashes and the saved28/30checkpoint SHA
verified; STOP removed. Fresh worker/reporter PIDs and logs:
.cache/real_control_resume.json. Wait for actual measured battery throughput
before updating ETA; reconnecting AC does not require restarting or recipe edits.
Power-state event recorded in execution_notes.json; raw wall costs are not
directly comparable across power states. No scientific source/config changed.
Historical explicit pause03:26:117/144repair trajectories,261/288endpoint rows;
EuroSAT seed2027,5090params,sequential_GRAIL,frozen_BN,epoch28/30.
Pause/checkpoint SHA record: .cache/real_control_pause.json. Old logs preserved.

User decision December1: analysis paper. Primary working thesis: zero-shot
functional recovery and fixed-budget repairability are distinct, with inverse
ordering in tested settings. B1 is secondary. **No further mechanism diagnostics.**
Real-valued CNN6 control is the single remaining exploratory gap.
[Preregistered protocol](../results/real_valued_control/PROTOCOL.md),
[live report](../results/real_valued_control/REPORT.md). Sources frozen before
scientific outcomes (76sources). Six existing real parents, both datasets,
3seeds, exact compact trainable parameter counts42034/19098/5090. Six widths
selected within+/-2of proportional widths by parameter counts only; no padding.
Masks use scalar BN magnitude and are shared by all methods at a fixed budget.

Three tests, real gradient/update checks and18official GRAIL-class equivalence
checks passed. Active worker36772 holds compression_curve_runner.lock; do not
launch a duplicate. Logs/state under results/real_valued_control; fresh logs are
listed in .cache/real_control_resume.json.
C_none,official nonsequential GRAIL,sequential GRAIL,sequential dense direct;
budgets0/30, normal/frozen BN.72native conditions are complete;144new repair
trajectories (4320epochs) follow. Budget0aliases are not independent replications.
Report0vs30rank reversals for the fixed direct-minus-official-GRAIL pair and all
other pairs, plus within-setting rank correlations. Do not treat A0versus(A30-A0)
correlation as primary inverse-relation evidence. Validation only; no new tests.
STOP belongs in this study; completed30epoch trajectories resume from last.pt.
Run command: -m scripts.real_valued_control --run in the CUDA venv.
December2after lid closure: original worker31464 and reporter survived and
continued without restart;45/144repair trajectories verified at00:22Warsaw.
One raw epoch duration includes30364.9seconds, consistent with the system pause.
Preserve all raw timings; allocated/epoch wall clocks include suspension and
must not be treated as active compute or corrected by a guessed interval.
Execution notes and affected result/epoch: results/real_valued_control/execution_notes.json.
Completed model/logit hashes and all76frozen sources passed checks. Include the
timing caveat in the final report/proposal provenance after completion.

**Next AFTER this queue:** write a separate confirmatory protocol for ONE primary
hypothesis,about10NEWparent seeds/dataset,CIFAR-10.1plusoneunused dataset,once-only
untouched-data evaluation and paired bootstrap CIs. Audit prior exposure by
metadata only. Propose the protocol to the user before ANY confirmatory parent
training or evaluation. No confirmatory runs/data access are authorized yet.

## Completed structure/repair diagnostics B1--B3

Completed December1 at10:10Europe/Warsaw, before the December3 deadline.
B1 has36/36new cells, B2 has12mode cases and24loss replays; B3 has240/240endpoints
(120frozen,36new normal controls,84reused controls). Both audits passed:
552model/logit checks,71sources,455inputs;312raw JSON records in one verified ZIP.
All120frozen endpoints keep BN buffers fixed with trainable affine parameters.
The report contains inline B1/B2 tables and the complete40row B3 table at3/30epochs,
plus both figures. GPU idle and worker/reporter exit verified at11:26. Allocated
session wall time5.549h, excluding hibernation. Do not restart completed work.

B3 after30epochs: frozen BN changes full C_direct accuracy55.80->57.40CIFAR50%,
26.70->27.73CIFAR75%,85.50->87.63EuroSAT50%,52.70->57.63EuroSAT75%. It does
not remove its deficit against projection. A6 frozen gives60.47/39.70CIFAR and
90.13/73.73EuroSAT; no universal recipe wins. Plain removal worsens under frozen
BN in all four30epoch means; sequential GRAIL has mixed signs including-8.97pp
EuroSAT75%. Native B1 in-family output fitting wins5/6setting means,15/18paired
seed/removal cases. Next synthesize a supported paper claim with the user;
no new experiment, recipe or method rule is automatically selected.

Historical: user resumed December1 at09:36Europe/Warsaw; STOP was removed.
Verified all71frozen sources and paused checkpoint SHA before restart. The
EuroSAT seed2027,75%,sequential_GRAIL+proj,frozen_BN case resumed at29/30 and
completed30/30 without restarting. Last parent seed2028 subsequently completed.
Fresh worker/reporter log paths and PIDs: .cache/structure_resume.json. Old logs
are preserved. The reporting watcher started only after status became running.
Earlier user-requested hibernation pause was05:26,199/240endpoints; verified
checkpoint/optimizer/scaler/scheduler/RNG record: .cache/structure_hibernation_pause.json.
Completed records skip automatically; partial B3 resumes from last complete epoch.

User-authorized, deadline December3; diagnostic only, no GO gates, no test access,
no validation recipe/site/lambda selection. [Protocol](../results/structure_repair_diagnostics/PROTOCOL.md),
[final report](../results/structure_repair_diagnostics/REPORT.md). Sources/configuration
are separately frozen (71sources); all earlier studies remain unchanged.
Worker23444 exited; the shared compression_curve_runner.lock is released.
Historical log paths: .cache/structure_resume.json. Do not rerun completed work.
Four tests and real CUDA frozen-BN gradient/update/buffer checks passed.

B1 has36new0epoch cells plus36matched references,25/50/75%,both datasets,3seeds.
Output dense fitting projects per site before the next fit; activation maps are
fitted in the Hamilton family and folded without Frobenius projection. Penalty
centers and expanded-variable spaces match within each pair. The readout stays
real. Stacked-rank checks report when map/kernel feasible-set equivalence holds.
B2 probes A6 with augmentation/batch-stat BN and24complete first-epoch replays.
B3 has120new frozen-BN endpoints,36missing normal controls and84reused controls
(240rows total),5methods,50/75%,3/30epochs. BN running buffers stay fixed and
affine parameters train; dropout remains active. All other FT-low settings match.
Native B1/B2 complete before the longer B3 phase. No automatic travel pause.
STOP belongs in the new output; B3 resumes completed epochs. Raw runs stay local.
Commands: -m scripts.structure_repair_diagnostics --run and
-m scripts.report_structure_repair_diagnostics --watch in the existing CUDA venv.
The reporting watcher keeps B1's six-row paired table (including positive-seed
counts and requested C_direct-minus-B1a sign) and B2's combined eight-row table
inline throughout progress refreshes. It appends the single complete B3 table
after the numerical audit, then generates plots and a separate reporting audit.
Report-watch recovery December1: a transient PermissionError13 on state.json read
stopped only the watcher; numerical worker27048 continued. Added bounded10second
study-local read-open retries (including errno13 without winerror); four reporting
tests passed. Original reporter.err retained; restarted watcher uses
reporter_reads_resilient.log/.err. Local restart record: .cache/structure_report_recovery.json.

## Completed attribution ablation A1--A6

User-authorized diagnostic queue, deadline December2. No GO gates, no test access,
no validation method/site/lambda selection. [Protocol](../results/attribution_ablation/PROTOCOL.md),
[final report](../results/attribution_ablation/REPORT.md). Sources/configuration
hash-frozen separately; old E0--E3 and D1--D4 remain complete and unchanged.
Completed30November2026 at23:51Europe/Warsaw. All144factorial cells,6parents,
72full first-epoch replays and24A6endpoints are complete. Numerical and reporting
audits passed:336model/logit checks,66sources,110inputs; metadata archive246records.
Allocated session wall time1.029h. GPU idle verified at23:54. Do not restart.
Status/log: results/attribution_ablation/state.json, runner.log/runner.err.
Four tests and CUDA tracking/gradient/update checks passed; 66 source hashes pinned.

A6: excluding real-readout compensation lowers native mean accuracy but improves
30epoch accuracy in12/12paired parent/removal cases. Mean direct-to-ablation gains:
CIFAR50%55.80->60.50,75%26.70->38.47;EuroSAT50%85.50->89.90,75%52.70->70.50.
No consistent superiority over GRAIL/projection or removal. A5: batch-stat BN alone
reduces EuroSAT direct native accuracy by68.17pp at50%,53.80pp at75%; this is a
diagnostic association, not a proven full causal mechanism. A2: sequential GRAIL
projection raises50% native accuracy13.23->39.60CIFAR and18.77->78.90EuroSAT;
sequential C_direct gives50.90/87.93. Preserve the regularization caveat below.
Next synthesize the paper's claim with the user; no further experiment or method
rule is selected. Any rule requires FIT/CHECK and prior user review.

A1--A3 cover the full objective x structure-handling x fitting-input 2x2x2 cube:
144 zero-epoch seed cells, 25/50/75%, both datasets, three seeds. Add the missing
nonsequential dense-output cell; dense output controls share C_direct's projected
GRAIL penalty center. Original GRAIL dense/+proj and sequential C_direct cells
must replay exactly. Activation versus output also differs in regularization
space/center; do not label it a pure unregularized-loss causal effect.
A4 evaluates six parent validation accuracy/CE pairs. A5b reuses D3b and reports
absolute metrics plus augmentation/BN deltas. A5c replays72first epochs, logging
every batch for max/iteration1 loss; horizon3/30 and all old sampled losses must
match exactly. A6 has24endpoints: direct sites0--4, plain readout at5,50/75%,0/30epochs.
All report validation CE/accuracy and deployed CHECK consumer-output error as applicable.

Historical commands: `.venv-cuda/Scripts/python.exe -B -m scripts.attribution_ablation --run`,
and `-m scripts.report_attribution_ablation --watch` for final human tables/plots.
STOP belongs in results/attribution_ablation; completed A6 epochs resume from last.pt,
completed cells are skipped, unfinished A5 first-epoch replays repeat. Raw runs
are ignored; publish consolidated CSVs, one report, two plots and a metadata ZIP.
The earlier travel timer has exited and is not attached to this new queue.

## Completed follow-up diagnostics D1--D4

User-authorized diagnostic extension, deadline December 3; no GO gates, no new
test access and no lambda selection on validation. [Protocol](../results/compensation_diagnostics/PROTOCOL.md),
[zero-epoch table](../results/compensation_diagnostics/D1_zero_epoch.csv).
[Final report](../results/compensation_diagnostics/REPORT.md) and
[completion audit](../results/compensation_diagnostics/completion_audit.json):
queue finished on30November2026 at05:34Europe/Warsaw. D4 has228/228 endpoints,
D2 covers18/18 models and D3 has72/72 exact-recipe replays (1872 loss samples).
The audit passed61source,35input and456artifact checks. All90Hamilton identity
checks have zero weight change and identical logits. No lambda was selected.
Complete trade-off/loss plots and one lossless414-record JSON archive are saved.
GPU idle and worker/timer exit verified at08:36. Allocated session wall time4.835h.
Do not restart completed work automatically. Next interpret the completed
diagnostics and review the paper's central claim with the user; optional D5 is unrun.
D1 is complete (126 seed rows +42 means); four native projection-below-removal
cases trigger per-site D2b. Five implementation tests and CUDA gradient/update
checks passed; 61 source hashes and original inputs are pinned in the new protocol.
Historical run: `.venv-cuda/Scripts/python.exe -B -m scripts.compensation_diagnostics --run`.
Live status/log: results/compensation_diagnostics/state.json, runner.log, runner.err.
Original E0--E3 stays complete. Do not start a second GPU worker; the shared lock
is compression_curve_runner.lock. STOP belongs in the new diagnostic output.
Ridge varies only in C_direct; GRAIL alpha stays0.001. Local fits use direct
linear solves centered at GRAIL, so requested zero-center controls are included
at alpha0.1/1, budgets0/30, both fractions/datasets, all3seeds. Required D4 has
228 endpoints including36 explicitly reused original endpoints; no optional D5.
Raw per-run files remain local; use consolidated tables instead of browsing runs.

Travel pause for30November at07:30 was unnecessary: the queue completed first.
Timer PID29448 exited without creating STOP; worker10296 also exited.
Historical timer record/log/error: .cache/compensation_travel_pause.json, .log, .err.

Travel pause: scripts/pause_compensation_diagnostics.ps1 requests the local STOP
immediately, or at an explicit offset-bearing -At timestamp. -PlanOnly previews
without pausing. Scheduling requires an agreed date/time; no timer is installed
by creating the helper. Wait for worker exit before closing the laptop. D4
resumes from last.pt with optimizer/scaler/scheduler/RNG; a partial epoch repeats.
To resume, first verify no worker is active, remove only this study's STOP, then
restart the frozen --run command and the report --watch process above. Completed
results are skipped; an unfinished D3 loss replay restarts its short replay.

## Completed original queue

E0 completed 378/378 rows at 13:05 Europe/Warsaw; its audit passed 756 artifact,
48 source and 35 input hashes. **E1/E2/E3 are complete.** E2 finished at22:32;
E3 and the queue finished at23:50Europe/Warsaw on2026-11-29. All four audits passed;
the keep-awake request was released and GPU idle was verified. Check live files
before resuming anything; no new experiment is automatically queued.

- [Worker state](../results/go_no_go/state.json), [queue state](../results/go_no_go/night_queue_state.json), [queue log](../results/go_no_go/recovery_queue.log).
- Historical phase logs: results/go_no_go/E3_resilient.log and E3_resilient.err.
  Do not rerun the completed queue.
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
gate, so the mechanical verdict is PIVOT-WEAK. Full30epoch direct-minus-projection
means are negative in all six dataset/removal settings. At75%removal E3's LR replay
improves30epoch accuracy, but direct fitting remains below projection and removal
at both10/30epoch budgets on both datasets. This does not isolate a causal mechanism.
E1/E2/E3 are exported as verified CSV/ZIP pairs. Use scripts/archive_go_no_go.py
verify/restore with the phase name before reproducing frozen paths in a clone.
The [final report](../results/go_no_go/REPORT_go_no_go.md) and FINAL_SUMMARY.json
retain exact gates, long-budget/scratch means, E3 signs, crossing budgets and costs.
S5 is the user-approved Taylor-FO: identity gates, teacher-argmax CE on FIT,
mean squared four-component grouped minibatch gradient. All six parents passed
nonzero/nonconstant checks; stop if more than 10% of unit scores are numerically
zero. Definitions/evidence: protocol and additional_checks.json.
The completed queue used about11.752allocated CUDA-session hours; historical parent
epoch time is2.171hours separately. These are wall-time accounting figures, not
integrated GPU utilization. Lower-priority label-axis/real E0b/PHM remain unrun.
[Plan](PLAN_IJCNN2027.md). Final scientific/publication decisions belong to the user.

## Evidence to consult when relevant

- [Portfolio review and experiment index](RESEARCH_STATUS.md): alternatives, earlier controls and test-access correction.
- [CIFAR severity and saved-logit analysis](../results/cifar_grouping_severity/REPORT.md): 18 completed trajectories; accuracy and CE severity interactions disagree.
- [Grouping repair](../results/grouping_repair_curve/INTERPRETATION.md), [component selection](../results/component_selection_study/INTERPRETATION.md), [compact scratch](../results/compact_scratch_study/INTERPRETATION.md).
- [Mathematics](HAMILTON_GROUPING_MATH.md), [recovery-cost analysis](../results/repair_cost_analysis/REPORT.md).
- [Compensation draft](../paper/compensation/draft.pdf): six pages, two figures, four tables,12canonical citations; E0 only. It needs revision to incorporate the now-completed E1–E3. [Build details and preserved grouping draft](../paper/README.md).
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
