# HypercomplexNNRedundancy

Research toward IJCNN 2027 on compression and adaptation of quaternion neural networks.
Updated 2026-12-02.

## Where we stand

We are developing an analysis paper: does good accuracy immediately after
compression predict good accuracy after repair? Existing QNN results show ranking
reversals. Fitting inside the Hamilton family versus projecting afterwards is a
secondary result. These are exploratory findings, not a new-method claim.

The final exploratory study, the real-valued CNN6 control, is **complete**;
[results and audits](results/real_valued_control/REPORT.md). At medium/strong
compression the ranking reverses in real CNNs too; mild compression with frozen
BN is an exception. This broadens the phenomenon beyond Hamilton layers.

The [current article](paper/draft.pdf) is built: **5 pages including
references**, anonymous IEEE format. [One-page changelog](paper/changelog.pdf).
The [confirmatory protocol](docs/CONFIRMATORY_PROTOCOL_PROPOSAL.md) remains
**DRAFT**. Idea cutoff:10January2027; [IDEAS](IDEAS.md) tracks validation-only
exploration. No freeze/run or CIFAR-10.1/SVHN download/loading before approval
of the frozen version. No new mechanism diagnostics are queued.

## Start here

| Need | Read |
|---|---|
| Results and earlier research | [Study index](docs/RESEARCH_STATUS.md) |
| Next decisions | [Research plan](docs/PLAN_IJCNN2027.md) |
| Live progress and commands | [Operational state](docs/CURRENT.md) |
| Manuscripts and builds | [Paper guide](paper/README.md) |
| Scientific scope | [Project](PROJECT.md) |
| Sources | [Literature](LITERATURE.md), [canonical bibliography](references.bib) |

Superseded manuscript files are retained in Git history, not as extra working copies. Earlier studies used both official test sets; current
exploratory diagnostics permit no new test access.

Individual run files are evidence. Read the study reports and consolidated
CSV tables first; use raw artifacts only for a specific audit or reproduction.
