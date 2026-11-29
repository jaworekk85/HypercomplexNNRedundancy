# Go/no-go pilot v2

Start with [the registered scientific protocol](PROTOCOL_go_no_go.md),
[the E1/E2/E3 implementation addendum](PROTOCOL_E1_E2_E3.md) and
[deviations/failures](DEVIATIONS.md). Current activity is documented in
[docs/CURRENT.md](../../docs/CURRENT.md); historical launch files do not schedule
new work. No new test access is permitted.

The E0--E3 queue completed on29November2026 at23:50Europe/Warsaw. All audits
passed; no worker remains active. [Final report](REPORT_go_no_go.md) and
FINAL_SUMMARY.json retain the mechanical PIVOT-WEAK verdict and all final
long-repair/scratch/LR-rewind comparisons. The current manuscript still reports
E0 only. Lower-priority work remains outside this completed queue.

The first overnight worker stopped at99E0 rows on a Windows file-sharing error.
Recovery retains frozen numerical sources and adds a separately registered
operational retry. The authorized serial order is E0/E1/E2/E3. Label-axis and
PHM Track B are lower-priority pending work, outside this queue.

Git retains source/configuration registrations, checks and completed metrics.
Generated checkpoints, logits, raw data, environments and running logs remain
local. Reproduction/resume requires the exact parent/data assets listed in
`protocol.json`; a code-only clone does not contain those assets. Runtime state,
aggregate CSV/JSON and the running report can change while the worker is active.
Only an existing completion audit establishes that a phase finished.
The [closed E0 record](E0_COMPLETED.md) and `E0_COMPLETED.json` retain its complete
378-row outcome independently of the active root report for later phases.

For E1 onward, Git stores one completed CSV and one lossless metadata ZIP per
phase, plus its completion audit. Individual run/mask/native JSONs and live
state/reports remain local. E1_records.zip contains703original JSON records,
including360run results,180masks,162native metadata files and the audit. Its
manifest retains hashes of their exact bytes; model/logit artifacts were checked
before export. Large model/logit assets still need to be supplied separately.

```powershell
.venv-cuda/Scripts/python.exe -B -m scripts.archive_go_no_go verify E1
.venv-cuda/Scripts/python.exe -B -m scripts.archive_go_no_go restore E1
```

Restore available phase archives before resuming a fresh clone: the frozen
numerical runners retain their original local paths. Restoration refuses to
overwrite different records. For later phases, run the analogous create command
only after their completion audit. Packaging does not delete or modify raw files.

The unchanged official GRAIL subset is vendored with its MIT license and
upstream commit/blob provenance in `third_party/grail_vision`. Restore/verify its
registered cache path before using these modules:

```powershell
.venv-cuda/Scripts/python.exe -B -m scripts.bootstrap_go_no_go_grail
```

With the original registered assets present, recovery can be verified using
`scripts.go_no_go_resilient --prepare`. Do not launch a second queue while a
worker is active. `STOP` is a local pause flag and is intentionally ignored by Git.
All final scientific/publication decisions belong to the user.
