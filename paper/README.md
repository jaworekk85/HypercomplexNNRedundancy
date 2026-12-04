# Current IJCNN manuscript

**[Function Recovery and Fine-Tuning in Compressed Quaternion Convolutional Networks](draft.pdf)**
([LaTeX](main.tex)): 6 Letter pages including references, 22 canonical citations,
three figures and three tables. Anonymous IEEE conference format, with AI-use
acknowledgment and citations in assisted sections. All current measurements
are completed audited exploratory validation results. Section VI is marked TBD.

The literature revision credits POEM's existing ranking reversal and GRAIL's
sequential transformer fitting, adds CORP and the latest LLM recovery study,
and narrows our contribution to the controlled QNN evidence. The completed,
audited Q-ResNet extension adds an architecture table and its parent-level
exception. Real A6 now fills both real-valued panels of the endpoint figure.
December 3 feedback makes A6 the fourth, exploratory contribution at half
removal, distinguishes the larger CNN6 reversal from the smaller ResNet effect,
and changes formal gatekeeping to H1 -> H3 -> H2. ResNet is proposed only for
H3; no confirmatory architecture is added to H1/H2 or activated by this edit.

December 4 readability revision: write for a computer scientist with basic
machine-learning knowledge. Explain each necessary acronym, architecture,
dataset and method when first used; make the abstract understandable on its
own. CNN6 means six convolutional layers; A6 is an experiment label, not a
new algebra. Use "starting network", "next layer", "final classifier" and
"fine-tuning" instead of unexplained lab terms. Apply the same standard to
captions, table headers and plot legends. Bibliographic titles retain their
published wording. Numerical results, comparisons and protocol decisions are
unchanged by this editorial revision.

## Files

| Need | File |
|---|---|
| Read the paper | [draft.pdf](draft.pdf) |
| Edit the text | [main.tex](main.tex) |
| What changed and where details moved | [changelog.pdf](changelog.pdf), [source](changelog.tex) |
| Data/figure generation and lineage | prepare.py, evidence.json |
| PDF/reference/layout checks | check.py, build_report.json |
| Verified official BibTeX exports | literature.json |
| Unmodified IEEE class/style and license | vendor/ |

`numbers.tex`, `results.tex`, `references.bib`, `concept.pdf`, `ranking.pdf` and `two_endpoints.pdf` are generated
from audited tables and the root canonical `references.bib`. Do not edit numerical
cells or the citation subset manually. Build intermediates stay in ignored `build/`.
The endpoint scatter includes audited A6 endpoints for QNNs and real CNNs.
The folder contains one active manuscript; old drafts/builders are removed.
Their last committed files are available in Git at `dc96482`.

## Build

From the repository root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File paper/build.ps1
```

Uses the existing `.venv-cuda` environment, cached Tectonic and TeX resources.
`-Python` and `-Tectonic` override their paths; `-FetchMissingResources` explicitly
allows missing TeX resources. The build regenerates tables/vector figures,
compiles both PDFs and checks the page counts, anonymity, embedded fonts,
canonical citations and source/evidence/template hashes. It performs no model
inference, training or protected dataset access. Underfull-line warnings may
remain; overflow and unresolved citations fail verification. This is not PDF
eXpress validation or independent scientific review.

For Overleaf use `main.tex`, `changelog.tex`, generated tables/macros/bibliography,
the three figure PDFs and `vendor/`. Keep the same relative paths. Canonical
bibliography: [root references.bib](../references.bib).

[Confirmatory protocol](../docs/CONFIRMATORY_PROTOCOL_PROPOSAL.md):**DRAFT**.
No freeze/run or CIFAR-10.1/SVHN download/loading before approval of a frozen
version after the 10 January 2027 idea cutoff. [IDEAS](../IDEAS.md) records
validation-only exploration; no new mechanism diagnostics are queued.
