# HypercomplexNNRedundancy

Research toward the International Joint Conference on Neural Networks (IJCNN) 2027
on compression and adaptation of quaternion networks. Updated 2026-12-04.

## Where we stand

We are developing an analysis paper: does good accuracy immediately after
compression predict good accuracy after additional training? Existing quaternion
network results show that the ordering of methods can reverse. A second comparison
studies fitting weights under quaternion constraints versus enforcing them after
fitting. These are exploratory findings, not a new-method claim.

The ordinary real-valued network comparison is **complete**;
[results and audits](results/real_valued_control/REPORT.md). The ranking also
reverses at medium/strong compression, with exceptions at mild compression.
The [residual-network and classifier comparison](results/repair_replication/REPORT.md)
is complete too. It tests a deeper architecture and the A6 variant, which keeps
the inherited final classifier during compensation and trains it afterwards.

The [current article](paper/draft.pdf) is built: **6 pages including
references**, anonymous conference format. The December 4 rewrite explains names
and notation for readers with basic machine-learning knowledge.
[One-page changelog](paper/changelog.pdf).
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
