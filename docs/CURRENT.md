# Current research state

Updated 2026-12-02. Human entry point: [README](../README.md).
Scientific scope: [PROJECT](../PROJECT.md). Next decisions: [plan](PLAN_IJCNN2027.md).

## Active study: real-valued CNN6 control

[Protocol](../results/real_valued_control/PROTOCOL.md),
[report](../results/real_valued_control/REPORT.md).
Six existing parents; CIFAR-10/EuroSAT, three seeds, four methods, 0/30 repair
epochs, normal/frozen BN. Compact trainable counts match QNN budgets exactly:
42,034 / 19,098 / 5,090. Widths and actual removal fractions differ between
families. The queue has 72 native conditions and 144 repair trajectories.
Zero-epoch aliases shared between BN recipes are not independent replications.

Read these files for live status; do not infer completion from this document:

- `results/real_valued_control/state.json`: status, worker PID and current case.
- `results/real_valued_control/progress.json`: completed and expected counts.
- `.cache/real_control_resume.json`: current worker/reporter log paths.
- `completion_audit.json` and `reporting_audit.json` in the output: both must
  pass before treating the report as final.

Resumed December 2 on battery. `execution_notes.json` preserves power/suspension
provenance. Raw epoch/session wall times include sleep and changing power states;
do not interpret them as active GPU time or subtract a guessed interval.

## Run, pause and resume

Use the existing `.venv-cuda` environment. Do not start a duplicate worker;
`compression_curve_runner.lock` is shared with older studies.

```powershell
.venv-cuda/Scripts/python.exe -B -m scripts.real_valued_control --run
.venv-cuda/Scripts/python.exe -B -m scripts.report_real_valued_control --watch
```

A local `results/real_valued_control/STOP` requests a pause. Wait for worker exit
before closing the laptop. For an authorized resume, verify source/checkpoint
hashes and that no worker is active, remove only this study's STOP, start the
worker, then the watcher after state becomes running. Completed cases skip;
partial repair resumes from `last.pt` at the last completed epoch with optimizer,
scaler, scheduler and RNG restored. Preserve original logs.

## Scientific decision and next action

Analysis paper: zero-shot functional recovery and fixed-budget repairability
are distinct; test inverse ordering rather than assume it. QNNs remain primary,
real CNNs provide a generality control, and B1 is secondary. **No further
mechanism diagnostics.** Report all prescribed methods/settings and negative
results. Use fixed direct-minus-GRAIL pairs and within-setting rankings;
correlating initial accuracy with its own improvement is not primary evidence.

After this queue, propose ONE confirmatory hypothesis/protocol: about ten NEW
parent seeds per dataset, CIFAR-10.1 plus one unused dataset, once-only evaluation
and paired bootstrap CIs. Audit prior exposure by metadata only. **User approval
is required before any confirmatory training or new evaluation-data access.**

## Evidence and safeguards

[Study index](RESEARCH_STATUS.md) links completed E0-E3, D1-D4, A1-A6, B1-B3 and
older work. Do not rerun them automatically. Optional D5 remains unrun.
Registered numerical sources/configurations/protocols and input paths are frozen;
add new modules for numerical changes. Keep raw checkpoints, logits, failure
records and audits. Publish consolidated tables and verified metadata archives.

Read [AGENTS](../AGENTS.md), PROJECT and [LITERATURE](../LITERATURE.md) before code;
use `references.bib`. Verify tracked variables, gradients and updates before
experiments. Distinguish real parameters, quaternion units, sparsity and physical
architecture savings. Current diagnostics are validation only; earlier work used
both official tests, so no globally unopened-test claim is valid. Site/lambda or
recipe rules need FIT/CHECK and prior user review, not validation selection.
