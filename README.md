# HypercomplexNNRedundancy

Research toward IJCNN 2027: compressing quaternion neural networks while preserving useful behavior.
This page is the human starting point. Individual run files are technical evidence, reached through reports.

## What matters now

Updated 2026-12-02. **E0–E3, D1–D4, A1–A6 and B1–B3 are complete; the real-valued control is running.**

Decision: an analysis paper on zero-shot recovery versus repairability; B1 is
secondary and mechanism diagnostics are closed. The final exploratory control
uses real CNN6 parents at exactly matched compact parameter counts, four methods,
normal/frozen BN and0/30repair epochs. [Protocol](results/real_valued_control/PROTOCOL.md),
[live inline results](results/real_valued_control/REPORT.md). Validation only.
After this, prepare a10new-parent-seed confirmatory proposal using untouched
evaluation data and paired bootstrap CIs, for user approval before any run.

New diagnostics isolate matched fit-in-family versus fit-then-project pairs,
check A6's BN/augmentation sensitivity, and compare one prespecified frozen-BN
repair recipe with matched normal-BN controls. [Protocol](results/structure_repair_diagnostics/PROTOCOL.md),
[final report with all inline tables](results/structure_repair_diagnostics/REPORT.md).
Finished December1 at10:10Europe/Warsaw; numerical and reporting audits passed.
Frozen BN improves full direct fitting's30epoch accuracy in all four setting means,
but its deficit against projection remains. Effects for other methods have mixed
signs. No GO gates, test access or validation-based method/recipe selection.

Attribution diagnostics compare objective, structure handling and sequential fitting
in a full2x2x2table. Excluding readout compensation improves30epoch accuracy in
12/12paired cases while lowering native mean accuracy. Direct fitting is also
sensitive to batch-stat BN, especially on EuroSAT. These are diagnostic results;
no consistent superiority or new method rule is established.
[Complete tables, parent metrics, loss spikes and figures](results/attribution_ablation/REPORT.md).
Finished November30 at23:51Europe/Warsaw; both audits passed. No test access or
validation-based method selection. [Operational state](docs/CURRENT.md).

Diagnostics cover projection conventions, weight/Gram conditioning, BN/augmentation
stability and the complete ridge trade-off, including the requested zero-centered
ridge control. All228D4endpoints and the final audit are complete. Stronger ridge
improves recovery but no prescribed setting beats projection's30epoch mean in any
of the four dataset/removal regimes. No test access or validation-based lambda selection.
[Diagnostic protocol](results/compensation_diagnostics/PROTOCOL.md),
[final diagnostic report](results/compensation_diagnostics/REPORT.md),
[D1: existing zero-epoch accuracy and CE](results/compensation_diagnostics/D1_zero_epoch.csv).
Finished November30 at05:34Europe/Warsaw, ahead of the December3 deadline.
[Audit and operational records](docs/CURRENT.md).

Direct Hamilton-constrained fitting preserves much more accuracy immediately after pruning than GRAIL followed by projection. After 30 repair epochs it loses to projection in all six dataset/removal means. LR rewinding at 75% removal improves accuracy but does not reverse that ranking. The mechanical verdict is **PIVOT-WEAK**. [Complete results and interpretation](results/go_no_go/REPORT_go_no_go.md).

Three-parent validation means, removing 50% of whole quaternion units at each site:

| Dataset | Before repair: GRAIL+proj / direct | After 3 epochs: GRAIL+proj / direct |
|---|---:|---:|
| CIFAR-10 | 13.23% / **50.90%** | **51.33%** / 49.00% |
| EuroSAT | 18.77% / **87.93%** | 81.27% / **82.00%** |

Per-site unit removal is different from whole-model parameter savings. [Completed E0 report](results/go_no_go/E0_COMPLETED.md).

| Study | Question | Status |
|---|---|---|
| E0 | Does direct constrained compensation beat reconstruction followed by projection? | Complete; zero-repair gate GO |
| E1 | Which whole units should we remove? | Complete; selection gate NOT-GO |
| E2 | How long does the benefit survive repair, compared with scratch training? | Complete; 3-epoch gate NOT-GO |
| E3 | Do conclusions depend on the learning-rate schedule? | Complete; rewind does not restore direct-fit advantage |

## Where to go

- **[Next steps and decision rules](docs/PLAN_IJCNN2027.md)** — the research plan.
- **[New article draft](paper/compensation/draft.pdf)** — six pages on Hamilton-constrained compensation, based on completed E0.
- [Previous grouping draft](paper/draft.pdf) — preserved checkpoint.
- [Earlier research and reports](docs/RESEARCH_STATUS.md) — the experiment index.
- [Literature](LITERATURE.md) and [canonical bibliography](references.bib).
- [Operational state](docs/CURRENT.md) — live-file pointers and instructions for agents.

Protocols and checks stay with each study. Current grouping models have no test predictions; earlier studies used both test sets. This pilot permits no new test access. No novelty or submission-readiness claim is implied.

Completed E1–E3 results are retained as one CSV/ZIP pair per phase, with audited metadata. [Files and restoration](results/go_no_go/README.md). The linked manuscript still reports E0 only; its claims need revision using the full results.

For implementation use the existing CUDA venv, [agent guidance](AGENTS.md) and [pilot setup](results/go_no_go/README.md). [Paper build instructions](paper/README.md).
