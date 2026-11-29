# Literature index

[references.bib](references.bib) is the canonical citation database. This is a
navigation index, not a systematic review or evidence of priority. Read the
relevant primary source before making a detailed claim.

## Current contribution assessment

The [critical review](docs/PAPER_CRITICAL_REVIEW_2026-11-28.md) finds that the
current six-page draft still needs a more distinctive explanatory result.
Architectural grouping penalties, improved recovery and a negative bounded
search do not by themselves identify learned quaternion semantics. The
[contribution matrix](docs/PAPER_CONTRIBUTION_2026-11-28.md) separates hypotheses,
measurements, interpretations and nearest work. It is not a general QNN-versus-real
comparison or a new-method claim. Next select falsifiable hypotheses, not more
references for their own sake; see [the plan](docs/PLAN_IJCNN2027.md).

## Reading map

| Topic | Canonical keys |
|---|---|
| Quaternion implementation and inductive biases | `GaudetMaida2018DeepQuaternion`, `Comminiello2024InductiveBiases`, `ShahadatMaida2024CrossChannel` |
| Quaternion pruning and compression | `Vecchi2020`, `Singh2026`, `Chaudhary2024`, `PoppelbaumSchwung2025TimeCompression` |
| Redundancy, merging and channel reconstruction | `Ayinde2019`, `Kim2020`, `He2017ChannelPruning`, `Ebid2025`, `Maroudis2026` |
| Grouping, permutations and adaptation | `Wang2019FLGC`, `Zhang2021StructuredShuffle`, `Martinez2021PermuteQuantizeFineTune`, `Jordan2023REPAIR` |
| Recovery versus representational information | `Bansal2021ModelStitching`, `Smith2025FunctionalAlignment` |
| Fresh-training baseline and optimization | `Liu2019RethinkingPruning`, `BillCox2024LossSurfaces` |
| Algebra families and implementation provenance | `Valle2024VNets`, `VieiraValle2022ELM`, `NiemczynowiczKycia2025`, `NiemczynowiczKycia2026` |
| Statistical interpretation | `Lakens2017Equivalence` |
| Confidence calibration and temperature scaling | `Guo2017Calibration` |

The [checked mathematics](docs/HAMILTON_GROUPING_MATH.md) distinguishes input-only
family symmetries, signed/joint transformations, projection error and a
fixed-consumer perturbation bound. Generic projection/Lipschitz arguments and
the scratch baseline are standard; no theorem-priority claim is made.

## Detailed audits and source records

- [Full annotated review](docs/archive/LITERATURE_2026-11-07.md), with historical
  relative links originally written for the repository root.
- [Learned grouping novelty audit](docs/LEARNED_GROUPING_NOVELTY_AUDIT.md).
- [Input encoding review](docs/INPUT_ENCODING_REVIEW.md).
- [Grouping exchange audit](docs/literature/GROUPING_EXCHANGE_PRIOR_ART_2026-11-26.md).
- [Literature audit directory](docs/literature/), including dated mechanism,
  component-selection and manuscript contribution checks.
- [Structural hypotheses and equations](docs/STRUCTURE_HYPOTHESIS.md), a historical
  mathematical record rather than the active experiment queue.

The preserved grouping paper cites 25 existing canonical sources. Its generated bibliography is
verified by [the current citation check](paper/literature_verification_completed.json).
The [earlier verification](paper/literature_verification.json) and raw BibTeX
exports under `docs/literature/exports/` retain retrieval scope, hashes and access
limits. Bill/Cox publisher metadata and Liu author metadata were checked; no new
BibTeX download is claimed for this cleanup, and the OpenReview export remained
inaccessible. `Smith2025FunctionalAlignment` is canonical but not currently cited
in the paper. No exact-duplicate absence or exhaustive novelty claim is inferred.

2026-11-29: the saved-logit severity analysis uses standard temperature scaling
from `Guo2017Calibration`. The official PMLR inline BibTeX was downloaded and
nine metadata fields verified; [retrieval record](docs/literature/exports/2026-11-29/calibration/verification.json).
The primary paper's temperature-scaling section was inspected. This adds one
canonical reference, without claiming method novelty or changing the 25 printed
paper citations. No systematic calibration literature review was performed.

The new compensation draft under `paper/compensation` prints12existing canonical
entries. Its generated subset and evidence hashes are verified independently;
this drafting step adds no new reference, literature search or BibTeX download.

2026-11-29 portfolio review: the lead is reopened beyond regrouping. Existing
GRAIL2026 and He2017ChannelPruning establish reconstruction/compensation; a new
whole-unit selection rule must engage Frantar2022OBC and meaningful structured
baselines. Selective PHM capacity also has prior art in
IbnAhad2026HypercomplexQuantization. These are ingredients and constraints on
claims, not proof that a useful Q-specific result is impossible.

`Kliushev2026QuaternionMaxVol` is a verified numerical-selection lead: quaternion
MaxVol/CUR and stability on matrix data, not an established QNN compression
result in the inspected abstract/section outline. Its BibTeX was manually
curated after export access failed; [verification/access limits](docs/literature/exports/2026-11-29/portfolio/verification.json).
No first-pruning-use or exhaustive novelty claim. See the
[cross-line evidence and candidate assessment](docs/RESEARCH_STATUS.md#cross-line-portfolio-review-2026-11-29).
