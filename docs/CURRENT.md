# Current research state

Updated 2026-12-04. [Summary](../README.md), [plan](PLAN_IJCNN2027.md),
[study index](RESEARCH_STATUS.md).

## Architecture/A6 extension complete; no worker queued

Completed December 3 at 00:40 Europe/Warsaw: all 18 native and 18 repaired new
conditions. Numerical audit passed; independent reporting checked 1,108 frozen
sources/inputs, recomputed accuracy/CE for 84 saved-logit endpoints (36 new,
48 reused), and verified 39 archived metadata records. No model inference was
needed for that reporting audit. [Final report](../results/repair_replication/REPORT.md),
[audit](../results/repair_replication/reporting_audit.json),
[registered protocol](../results/repair_replication/PROTOCOL.md).
Worker exited; do not restart the completed grid or launch new experiments.
Live run trees remain local; consolidated outputs and one metadata ZIP are tracked.

Q-ResNet-20 CIFAR means: direct 72.17 -> 85.10%, removal 12.40 -> 86.30%,
GRAIL+proj 23.30 -> 86.83%, A6 69.87 -> 86.97%. Direct finishes below removal
in 2/3 parents (one +0.30pp exception) and below GRAIL in all three. Compact
137,290 / parent 271,594 real trainables: half internal-unit removal, not CNN6's
all-convolution topology. Real CNN6 A6 ends -0.73pp relative to removal on CIFAR
and +0.30pp on EuroSAT; improves over full direct but is not uniformly superior.
All results remain exploratory validation from three parents per setting.
December 3 feedback limits any ResNet confirmatory extension to H3 ONLY, never
H1 or H2. DRAFT v4 proposes ten new CIFAR ResNet parents and two additional
CIFAR-10.1 H3 bounds, pending approval. No new experiments or data access.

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
IUT at+1pp with one-sided95%paired bootstrap bounds, CNN6 only. Formal sequence
is H1 -> H3 -> H2 per December 3 feedback. H3 is tested after H1; the zero-epoch
B1 contrast H2 only after both pass. The SVHN arm requires8/10parents at>=90%validation
accuracy; all parents are retained and failure narrows inference to CIFAR-10.1.
H3 is a proposed extension pending review: A6-minus-removal has a one-sided95%
lower bound >0pp at0epochs and >-1pp at30epochs on every valid arm, formally
after H1 passes, independently of H2. Base H3 adds40repair trajectories;
the optional H3-only ResNet arm would add20more, subject to approval.
no confirmatory experiment has started. The manuscript now leads with the below-removal
result and includes A6 for QNNs and real CNNs. Its practical contribution is
exploratory: all five half-removal mean differences exceed -1pp, not a formal
non-inferiority result. Stronger compression has an exception. The CNN6 reversal
is larger than the ResNet effect (1.20pp versus paired parent SD1.32pp).
Until cutoff, exploration is CIFAR-10/EuroSAT validation only; log every new idea
in [IDEAS](../IDEAS.md). No new mechanism diagnostics unless explicitly requested.

The [current analysis manuscript](../paper/draft.pdf) has 6 pages including
references, 22 canonical citations, 3 figures/3 tables, anonymous IEEE formatting and
AI-use disclosure. [One-page changelog](../paper/changelog.pdf).
December 4 editorial rewrite explains architecture/method names and replaces
lab jargon in prose, captions and plot labels. All input hashes, numerical
macros and plotted values match the previous version; no scientific rerun.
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
