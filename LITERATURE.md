# Literature index

[references.bib](references.bib) is the canonical citation database. This is a
navigation index, not a systematic review or evidence of priority. Read the
relevant primary source before making a detailed claim.

## Current contribution assessment

The current paper studies zero-shot functional recovery versus fixed-budget
fine-tuning in quaternion CNNs, with a matched real-valued control and B1 as a
secondary structural result. See the [manuscript](paper/draft.pdf) and
[research plan](docs/PLAN_IJCNN2027.md). Earlier grouping reviews are indexed in
[RESEARCH_STATUS](docs/RESEARCH_STATUS.md) and concern the superseded narrative.
No new-method or first-in-literature claim is made.

## Reading map

The [current manuscript](paper/draft.pdf) adds verified official exports
for `Li2020FSKD`, `Luo2020CURL`, `SrinivasBabu2015DataFree`,
`Saukh2026CutLessFoldMore` and `Shin2024ReconstructionPitfalls`.
[Combined export/access record](paper/literature.json). CURL uses trained
limited-data recovery; the LLM paper concerns reconstruction/generalization,
not our fine-tuning experiment. These sources contextualize the analysis rather
than establish priority. The bounded literature check does not justify an
absolute claim that compensation exists only for real networks.

The [confirmatory proposal](docs/CONFIRMATORY_PROTOCOL_PROPOSAL.md) adds dataset
references `Recht2018CIFAR101` and `Netzer2011SVHN`, verified against official
release/arXiv and Stanford metadata on 2026-12-02. These support proposed data
provenance, not a method-novelty claim; no evaluation arrays were accessed.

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

The active manuscript cites 18 canonical entries; its subset, evidence and PDF
checks are in [build_report.json](paper/build_report.json) and
[evidence.json](paper/evidence.json). Superseded paper builds and citation-check
files were removed from the working tree; their last committed versions are
available in Git at `dc96482`. Raw prior BibTeX exports and access limits remain
under `docs/literature/exports/` and in canonical entry notes.

2026-11-29: the saved-logit severity analysis uses standard temperature scaling
from `Guo2017Calibration`. The official PMLR inline BibTeX was downloaded and
nine metadata fields verified; [retrieval record](docs/literature/exports/2026-11-29/calibration/verification.json).
The primary paper's temperature-scaling section was inspected. This adds one
canonical reference, without claiming method novelty or changing the then-current
paper citations. No systematic calibration literature review was performed.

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
