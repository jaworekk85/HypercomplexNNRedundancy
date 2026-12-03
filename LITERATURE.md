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

## Novelty check, 2026-12-02

**Assessment:** the defensible candidate contribution is a controlled empirical
study of compensation and subsequent repair in QNNs. The generic statement
that better immediate reconstruction need not give better fine-tuning is already
supported by prior results. This is a bounded primary-source review, not proof
of priority. No GPU work, new inference or protected-data access was performed.
Access, versions and BibTeX corrections are recorded in
[literature.json](paper/literature.json).

### Prior findings and overlap

| Primary source / canonical key | Inspected evidence | Consequence for our claims |
|---|---|---|
| [POEM](https://globals.ieice.org/en_transactions/information/10.1587/transinf.2023EDP7165/_f), `KammaWada2025POEM` | Section 4.5: VGG-16 with PRO, REAP goes from 57.19 to 69.09% and NRE from 60.20 to 68.28% before/after fine-tuning. Thus their ordering reverses. Section 4.6 reports a reconstruction-versus-no-reconstruction ablation whose final result favors reconstruction. | A generic ranking reversal is not new. PRO comparisons are not documented here as same-mask controls; they do not establish our particular below-removal result. Output-error reconstruction is also established prior art. |
| [GRAIL, published PDF](https://raw.githubusercontent.com/mlresearch/v328/main/assets/tang26a/tang26a.pdf), `GRAIL2026` | Page 5 explicitly recomputes Gram matrices using already-pruned prefixes in the transformer/LLM setting. | Sequential compensation is already described in GRAIL. Our non-sequential official vision implementation is one baseline implementation, not a description of every GRAIL setting. |
| [Cut Less, Fold More](https://proceedings.iclr.cc/paper_files/paper/2026/file/82a227f51354b7ebafea51023d547d29-Paper-Conference.pdf), `Saukh2026CutLessFoldMore` | Published 33-page PDF extracted; relevant passages inspected on pp. 4, 6, 19 and 22. Figure 3 and appendix Figures 10/12 report folding retaining its advantage through 1--5 epochs of fine-tuning. Its projection guarantee concerns parameter approximation, with a rank slack in the theorem. | It already connects immediate preservation and later fine-tuning. Our reversal is a contrasting observation under a different recipe; it does not refute that theorem or show folding generally fails. |
| [Reconstruction pitfalls](https://aclanthology.org/2024.emnlp-main.68/), `Shin2024ReconstructionPitfalls` | Reconstruction overfitting and generalization pitfalls in LLM pruning. | Do not claim discovery that reducing local reconstruction error can hurt model quality. Their problem is distinct from our fixed-mask, subsequent supervised repair comparison. |
| [QNN audio compression](https://arxiv.org/html/2510.21388v1), `Singh2026` | Inspected preprint Sections IV-B and IX-B: several norm-based pruning criteria; pruning plus ordinary fine-tuning outperforms pruning plus KD in the reported comparison. | An additional recovery ingredient can already hurt in QNN literature. The inspected study does not supply our direct Hamilton-constrained regression versus same-mask removal-only comparison. Final journal PDF identity remains unverified. |
| [CORP v3](https://arxiv.org/html/2602.05243v3), `Zhang2026CORP` | November 9 version: affine/logit ridge compensation; separate solves from uncompressed-model calibration, explicitly without sequential recalibration or fine-tuning. | Closed-form compensation and output/logit objectives are established ingredients. This source is not evidence about the outcome of subsequent 30-epoch repair. |
| [A Free Lunch in LLM Compression v3](https://arxiv.org/html/2510.14444v3), `Wagner2026FreeLunch` | May 20 version compares local reconstruction to full retraining/MaskLoRA and studies granularity, propagation and mask criteria. | Reconstruction versus retraining is an active existing question. This is not the same experiment as applying identical repair to reconstructed and removal-only initializations. Do not cite the anonymous early submission as if it were the latest version. |
| [Lossless reconstruction](https://www.mdpi.com/1424-8220/23/4/2102), `Lee2023LosslessReconstruction` | Section 4.5.2: accounting for BN affects accuracy when physically reconstructing a fine-tuned, channel-pruned network. | BN interactions are known. Their reconstruction means conversion to the compact network, not our least-squares compensation; it is not evidence for our proposed readout mechanism. |

### What could still earn space in our paper

- **Primary empirical contribution:** same-parent, same-mask, physically compact
  QNN comparisons showing that the strongest measured zero-epoch compensation
  can finish below removal-only after the same repair recipe. The matched real
  control shows that a Hamilton constraint is not necessary for this behavior;
  it does not establish a shared mechanism or absence of all algebra effects.
  No inspected source reproduced this exact controlled QNN comparison, but this
  is not an exhaustive absence or first-in-literature claim.
- **B1:** a useful matched empirical comparison of fitting within the Hamilton
  family versus fitting freely and projecting weights afterwards. Constrained
  least squares already minimizes its calibration objective over the feasible
  family; weight-Frobenius projection uses a different metric. This is not a new
  optimization principle and does not guarantee better held-out accuracy. Our
  negative CIFAR-75% result must remain visible.
- **A6:** an exploratory ablation about omitting classifier compensation, not a
  validated new algorithm. Other pruning work also leaves selected layers
  untouched for different reasons. Its practical recommendation requires the
  planned replication and H3; the present three-parent means are insufficient.

**Writing consequence:** position the paper as a controlled QNN study of two
evaluation endpoints, with POEM as explicit prior evidence of ranking reversal.
Do not present the reversal itself, sequential fitting, ridge regression, or
the superiority of a constrained training objective as methodological novelty.
Q-ResNet-20 and the proposed confirmatory study can strengthen robustness and
scope; they cannot retroactively make an established ingredient novel. The
manuscript and DRAFT hypotheses were not changed or frozen by this review.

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

The active manuscript cites 22 canonical entries; its subset, evidence and PDF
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
