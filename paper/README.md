# IJCNN drafts

The current compensation draft is **[Fitting within the Hamilton Family:
Post-Pruning Compensation in Quaternion CNNs](compensation/draft.pdf)**.
[LaTeX source](compensation/main.tex). It has six Letter pages, two figures,
four tables and 12 canonical citations, using all378closed E0 rows. E1--E3 are
explicitly outside its reported evidence. It is a research draft for author review.

Build it with `powershell -NoProfile -ExecutionPolicy Bypass -File paper/compensation/build.ps1`.
The build generates tables/figures from saved metrics, then verifies the PDF,
source/data hashes and bibliography. It does not run inference or change the old
draft. TeX resources are cached; `-FetchMissingResources` permits necessary downloads.

## Preserved grouping checkpoint

**Quaternion Channel Grouping under Structural Compression: Constraints,
Recovery, and Retraining**. [PDF](draft.pdf), [LaTeX](main.tex).

The current draft has six Letter pages including references, three printed
tables, two figures and 25 canonical citations. The
[critical scientific review](../docs/PAPER_CRITICAL_REVIEW_2026-11-28.md)
recommends continued research before submission: the central explanatory result
is insufficiently resolved. This is an agent assessment, not independent human
review. These grouping models have no test results; earlier project studies
evaluated both test sets, as documented in the
[portfolio review](../docs/RESEARCH_STATUS.md#cross-line-portfolio-review-2026-11-29).
No experiment is launched by a build.

The [contribution matrix](../docs/PAPER_CONTRIBUTION_2026-11-28.md) maps claims,
counterevidence and closest literature. The [experiment index](../docs/RESEARCH_STATUS.md)
consolidates reports and GPT/Claude review follow-up. Current decisions belong in
[CURRENT.md](../docs/CURRENT.md) and [the plan](../docs/PLAN_IJCNN2027.md).

## Build and checks

From the repository root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File paper/build.ps1
```

The script uses `.venv-cuda/Scripts/python.exe` (or Python on PATH) and Tectonic
from `.cache/paper-tooling/tectonic/tectonic.exe` (or PATH). Override with
`-Python <path>` / `-Tectonic <path>`. Tectonic 0.17.0 was used for this draft;
its resources/cache are local and ignored by Git.

The pipeline:

1. `prepare_completed.py` runs historical evidence checks in `prepare.py`,
   verifies 42 completed-study rows against model results/endpoints and generates
   the three printed tables plus the citation subset. Historical budget, seed
   and synthetic tables are omitted; their underlying evidence is still checked.
2. `plot_overview.py` and `plot_grouping_concept.py` generate the two PDF figures
   and provenance manifests. No duplicate PNGs are maintained in this folder.
3. Tectonic compiles `main.tex` into `build/` and copies `draft.pdf`.
4. `verify_references.py` checks the 25 cited entries against canonical metadata.
   `check.py` inspects the actual PDF, evidence/template/figure hashes, six-page
   layout, fonts, disclosures and citation resolution.

To inspect the existing build:

```powershell
.venv-cuda/Scripts/python.exe -B paper/verify_references.py
.venv-cuda/Scripts/python.exe -B paper/check.py
```

The checker uses PyMuPDF from `.cache/paper-tooling/python`. Plotting uses the
existing NumPy/Matplotlib environment. Preparation uses the standard library;
it also checks 24 historical model rows, six parent replays, 126 local rows and
eight synthetic rows. See [evidence.json](evidence.json),
[build_report.json](build_report.json) and
[literature_verification_completed.json](literature_verification_completed.json).
Historical verification records retain their original source scope.

For conventional TeX, run the three preparation/plot scripts first, then
`latexmk -pdf -outdir=build main.tex` from `paper/`. For Overleaf provide
`main.tex`, generated `references.bib`, `tables/`, PDF figures and the vendored
IEEEtran files. The root [references.bib](../references.bib) remains canonical;
never edit numerical table cells or the printed bibliography manually.

## Format, disclosure and remaining review

The author instructions were checked on 2026-11-26; recheck before submission.
The [IJCNN initial instructions](https://ijcnn.org/2027/authors/initial-author-instructions)
specify Letter, two columns, 10-point type, anonymous authors and no page numbers.
The standard six pages include references; paid extra pages are listed there.
A separate author page had conflicting A4/seven-page placeholders, so this draft
follows the initial instructions linked from the Authors menu.

Unmodified IEEEtran v1.8b class/style files come from the maintainer's
[CTAN distribution](https://ctan.org/pkg/ieeetran); notices and hashes are in
[vendor/template.json](vendor/template.json). Font sizes/margins were not reduced.
The local check passes with embedded Times-compatible fonts, no overfull boxes
or undefined citations. Underfull paragraph/bibliography warnings remain. This
is not IEEE PDF eXpress validation or human scientific review.

The initial instructions require AI disclosure in acknowledgments and citations
in affected sections. The draft uses `OpenAI2026Codex` markers and an accurate
acknowledgment; rewriting with Codex does not reduce the disclosure scope.
Human authors must review scientific claims, sources and the final disclosure.

Build history: a sandbox font download failed before an approved network-enabled
build fetched it. A small table overflow and a checker count of the AI macro
were corrected. Numerical-study sources and results were unaffected. Detailed
KHNN tracking and EuroSAT precision failures remain in the experiment reports.
Before final test/submission, strengthen the contribution, freeze the evaluation,
audit split access and obtain independent human scientific review.
