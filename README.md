# HypercomplexNNRedundancy

Research toward IJCNN 2027: compressing quaternion neural networks while preserving useful behavior.
This page is the human starting point. Individual run files are technical evidence, reached through reports.

## What matters now

Updated 2026-11-30. **The E0–E3 queue is complete; no experiment is running.**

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
