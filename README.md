# HypercomplexNNRedundancy

Research toward IJCNN 2027 on compression and adaptation of quaternion neural networks.
Updated 2026-12-02.

## Where we stand

We are developing an analysis paper: does good accuracy immediately after
compression predict good accuracy after repair? Existing QNN results show ranking
reversals. Fitting inside the Hamilton family versus projecting afterwards is a
secondary result. These are exploratory findings, not a new-method claim.

The final exploratory study is the **real-valued CNN6 control**, with exactly
matched compact parameter counts. It is running; its [report](results/real_valued_control/REPORT.md)
contains partial results until completion audits pass. No further mechanism
diagnostics are planned.

Next comes a confirmatory protocol proposal for new parent seeds and untouched
evaluation data. It requires user approval before training or evaluation.

## Start here

| Need | Read |
|---|---|
| Results and earlier research | [Study index](docs/RESEARCH_STATUS.md) |
| Next decisions | [Research plan](docs/PLAN_IJCNN2027.md) |
| Live progress and commands | [Operational state](docs/CURRENT.md) |
| Manuscripts and builds | [Paper guide](paper/README.md) |
| Scientific scope | [Project](PROJECT.md) |
| Sources | [Literature](LITERATURE.md), [canonical bibliography](references.bib) |

The compensation manuscript still reports E0 only; both PDFs are checkpoints
awaiting revision. Earlier studies used both official test sets; current
exploratory diagnostics permit no new test access.

Individual run files are evidence. Read the study reports and consolidated
CSV tables first; use raw artifacts only for a specific audit or reproduction.
