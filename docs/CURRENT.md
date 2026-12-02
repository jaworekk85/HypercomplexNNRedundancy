# Current research state

Updated 2026-12-02. [Summary](../README.md), [plan](PLAN_IJCNN2027.md),
[study index](RESEARCH_STATUS.md).

## GPU extension resumed by user

December 2: user explicitly released the GPU and authorized the previously
requested Q-ResNet-20 and real-CNN6 A6 extensions. One sequential worker uses
[this exploratory protocol](../results/repair_replication/PROTOCOL.md), separate
from the DRAFT confirmatory design. Check results/repair_replication/state.json
and .cache/repair_replication_launch.json for current stage and actual process.
STOP in that result folder requests a safe pause; never restart completed grids.
Q-ResNet uses existing CIFAR parents and internal-block removal; the optional
real A6 points reuse completed CIFAR/EuroSAT control baselines. Live run trees
are ignored; consolidated tables/report are tracked.

CPU-only literature review on December 2 found prior before/after fine-tuning
ranking reversal in POEM and sequential compensation in published GRAIL. The
candidate contribution is controlled QNN evidence, not discovery of either
generic ingredient. [Assessment and sources](../LITERATURE.md#novelty-check-2026-12-02).
The article now credits these precedents and the newer CORP/LLM studies.
No confirmatory-protocol change was made by this review.

## Real-valued control complete; confirmatory proposal awaits approval

Completed December 2 at17:58 Europe/Warsaw. All72native conditions,
144/144repair trajectories and288/288endpoint rows are complete. Numerical
and reporting audits passed:576artifact,76source and484input checks;
366metadata records in one verified ZIP. Worker/watcher exited.
[Final inline report](../results/real_valued_control/REPORT.md),
[numerical audit](../results/real_valued_control/completion_audit.json),
[reporting audit](../results/real_valued_control/reporting_audit.json).
Do not restart the completed queue.

At50/75% QNN-equivalent removal, sequential direct starts above official GRAIL
and finishes below it in24/24paired parent/budget/BN cases. These reuse six
parents, not24independent parent replications. At25% with frozen BN, mean
ordering does not reverse on either dataset. No universal inverse dependence
or common causal mechanism follows. Exact compact counts match QNN budgets;
source widths/training differ. Zero-epoch BN aliases are not new replications.

The [confirmatory protocol](CONFIRMATORY_PROTOCOL_PROPOSAL.md) is **DRAFT**:
no freeze/run or CIFAR-10.1/SVHN download/loading before approval of a frozen
version after the10January2027idea cutoff. H1 uses the approved four-condition
IUT at+1pp with one-sided95%paired bootstrap bounds; H2 is the zero-epoch B1
pair, tested only after H1. The SVHN arm requires8/10parents at>=90%validation
accuracy; all parents are retained and failure narrows inference to CIFAR-10.1.
H3 is a proposed extension pending review: A6-minus-removal has a one-sided95%
lower bound >0pp at0epochs and >-1pp at30epochs on every valid arm, formally
only after H1 and H2 pass. It adds40repair trajectories to the future plan;
no confirmatory experiment has started. The manuscript now leads with the below-removal
result and includes a two-endpoint plot; A6 is available only in the QNN panels.
Until cutoff, exploration is CIFAR-10/EuroSAT validation only; log every new idea
in [IDEAS](../IDEAS.md). No new mechanism diagnostics unless explicitly requested.

The [current analysis manuscript](../paper/draft.pdf) has 5 pages including
references, 21 canonical citations, 3 figures/2 tables, anonymous IEEE formatting and
AI-use disclosure. [One-page changelog](../paper/changelog.pdf).
Build/check: paper/build.ps1; table/figure preparation performs no model
inference or protected dataset access. Confirmatory Section VI is marked TBD.

## Evidence and operational provenance

E0-E3,D1-D4,A1-A6,B1-B3 and the real control are complete; the
[study index](RESEARCH_STATUS.md) links their reports. No further mechanism
diagnostics, optional D5, algebra grid or automatic reruns are queued.
QNNs remain primary; real CNNs provide a generality control and B1 is secondary.
Superseded manuscript files are retained in Git history, not as extra working copies.

Power/suspension provenance is in
[execution notes](../results/real_valued_control/execution_notes.json) and the
final report. Raw wall times include suspension and battery work; they are
not active GPU compute or an unadjusted cost comparison. No guessed interval
was subtracted. Historical PIDs/logs: .cache/real_control_resume.json;
checkpoint/pause record: .cache/real_control_pause.json. These do not authorize
another launch. Keep checkpoints, logits, failure records and frozen paths.

## Stable rules

Read [PROJECT](../PROJECT.md), [LITERATURE](../LITERATURE.md) and
[AGENTS](../AGENTS.md) before code; use references.bib. Registered numerical
sources/configurations/protocols and inputs are frozen; add new modules for
numerical changes. Confirm tracked variables, gradients and updates before
experiments. Distinguish real parameters, quaternion units, masked sparsity
and physical savings. Earlier studies used both official tests, so no globally
unopened-test claim is valid. Site/lambda/recipe rules require FIT/CHECK and
prior user review, not validation selection. Keep the existing CUDA venv.
