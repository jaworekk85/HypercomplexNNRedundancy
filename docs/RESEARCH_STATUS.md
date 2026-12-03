# Experiment report index

Updated 2026-12-03. [Current state](CURRENT.md) and [plan](PLAN_IJCNN2027.md)
are the authority for ongoing work. Earlier next-step suggestions below and in
closed reports are historical; they do not authorize another run.

## Current analysis-paper evidence

| Study | Question / finding | Read |
|---|---|---|
| E0-E3: compensation pilot | Stronger zero-shot direct fit loses its advantage after repair; selection and LR controls did not restore it. | [Report](../results/go_no_go/REPORT_go_no_go.md) |
| D1-D4: compensation diagnostics | Projection, conditioning, stability and ridge trade-offs; no lambda selected. | [Report](../results/compensation_diagnostics/REPORT.md) |
| A1-A6: attribution | Objective, structure and sequential fitting; readout ablation helps repair while lowering native accuracy. | [Report](../results/attribution_ablation/REPORT.md) |
| B1-B3: structure and repair | Matched structure comparisons and frozen BN; no universal recipe wins. | [Inline tables](../results/structure_repair_diagnostics/REPORT.md) |
| Real-valued control | Exact compact-parameter matching; 0/30-epoch ranking reversals, normal/frozen BN. Complete December2; both audits passed. | [Final report](../results/real_valued_control/REPORT.md) |
| Q-ResNet / real A6 extension | Residual mean reversal, with a 1/3-parent below-removal exception; A6 improves over full direct but not uniformly over removal. Complete December3; numerical and saved-logit reporting audits passed. | [Final report](../results/repair_replication/REPORT.md) |

Protocols, tables, failed checks and completion audits stay with each study.
For completed studies, use INTERPRETATION when listed, then REPORT/CSV for detail.
Raw run trees are for targeted reproduction, not the normal reading path.

## Historical grouping manuscript

The [contribution matrix](PAPER_CONTRIBUTION_2026-11-28.md) and
[critical review](PAPER_CRITICAL_REVIEW_2026-11-28.md) concern the older grouping
checkpoint. They retain the rationale for changing direction; they do not assess
the later analysis-paper evidence. The superseded manuscripts and retired
review helper are available in Git at `dc96482`. Historical reports preserve their original
seeds, split access and limitations.

## Cross-line portfolio review: 2026-11-29

The user requested a broad reassessment rather than more refinement of component
reassembly. This review indexes **112 result documents, 68 REPORT files and 62
study-family directories** across seven research lines. These counts are not
independent experiments: reports reuse parents, checkpoints and discovery cells.
[Inventory CSV](../results/research_portfolio_review_2026_11_29/inventory.csv),
[arithmetic/source audit](../results/research_portfolio_review_2026_11_29/summary.json),
[reproducer](../scripts/review_research_portfolio.py).
No model/weight loading, new forward pass, training or fresh test inference.
This is an agent portfolio assessment, not independent peer review or a full
rerun. Reports/protocols remain intact; selected numerical comparisons were
cross-checked against saved JSON, rather than copied only from prose.

### Why the narrative narrowed

Component reassembly began as a specific question: can individual scalar channels
be selected and repacked into compact Hamilton layers? Fixed-set controls then
separated retained information, producer realization, statistics and recovery.
This produced a coherent diagnostic chain, but its latest checklist displaced
comparison with the other research lines. A checked six-page draft fixed that
choice prematurely. The portfolio review reopens the topic decision; the current
grouping manuscript is a checkpoint, not the required final paper narrative.

### Measured evidence across the portfolio

| Research line | Existing evidence worth retaining | Main unresolved issue | Portfolio assessment |
|---|---|---|---|
| Whole-unit compensation and constrained consumer refitting | CNN direct-Q minus map-fold after matched3epoch repair: CIFAR +1.27/+3.33pp at25/50% units removed per site; EuroSAT +0.23/+1.37pp. Q ResNet50%: +1.10/+0.40/+2.50pp across seeds (mean+1.33). Same actual architecture/masks within each comparison. | LS reconstruction is established; scratch often wins under its larger budget, and some EuroSAT seeds are negative. Need a distinctive selection/geometry or resource-constrained contribution. | **Strongest measured foundation for a different lead.** |
| Single-site pairwise versus joint compensation | Multi-source Q fitting exceeds pairwise fitting on CNN6 by+1.90/+7.97pp at4/8removed units; CNN8 by+1.27/+3.70pp. Same masks/counts, no repair in these cells. | Multi-source ridge is established (GRAIL2026). These masks were inherited from pairwise selection, not jointly optimized for the new fit. | Supports improving which whole units are retained, without reassembling quartets. |
| Admissibility/projection geometry | Constrained fitting exceeds unweighted full-fit-then-project by about1.1--4.0pp in the four CNN depth/removal cells; data-weighted projection matches constrained fitting exactly in the strong control. | The equality is standard least squares, not a new algorithm. Frobenius error and actual data error differ; a predictive/selection use remains open. | Useful mechanism and control for the compensation lead. |
| Data-aware Q/real/PHM allocation | PHM-from-Q lowers held-out local MSE about6.5% early /0.55% late versus the equally optimized Q control. The old selector's PHM initializer used a different objective;128extra basis coefficients plus coarse widths excluded same-width PHM. | One parent/two sites. Later PHM adaptation gives+0.30pp but slightly worse CE and fails its gate. No actual matched-budget classification gain established. | **Best alternative with methodological room, higher empirical risk.** |
| Label-limited recovery | On the older CIFAR25% study, frozen supervised-teacher pseudo-label repair with zero new true repair labels reaches67.30% from compensated versus63.90% from pruned initialization. Self-pseudo variants can collapse. | Teacher already learned from all training labels. Genuine low-label-from-start SSL is only one seed; KD/SSL and QNN distillation already exist. | Third option: a deployment/resource question, not a first-distillation claim. |
| Grouping/reassembly and confidence | Initial mixing damage, initialization controls,30epoch recovery, bounded selection, scratch, fixed-site severity and saved-logit calibration are well documented. | No consistent component-selection gain or identified learned-semantic property; search is not converged; CE severity interaction is confidence-sensitive. | Retain as supporting controls/secondary research, **not compulsory central story**. |
| Pairwise redundancy, activations and initial baselines | Group-aware versus scalar scores, ablations, Q/real/circulant controls and coupled activations document failures of simple explanations. | Pairwise scores do not establish joint removability; width/compute and activation/saturation confounds remain. | Supporting motivation/controls rather than a stand-alone superiority claim. |

Units removed per site and whole-model parameter savings must not be confused.
The old CNN50% all-site arm has19,098real parameters (74.16%saving), whereas the
Q ResNet50% all-internal-site arm has137,290(49.45%saving). Never pool these cells
with the recent two/three-site grouping arms into one matched-budget ablation.
The CIFAR CNN50% direct-Q mean includes the reused discovery seed2026; its two
new-seed effects are+4.20/+3.30pp. EuroSAT50% has+2.60/+1.70/-0.20pp, not3/3wins.

### Where a new contribution could be developed

**Recommended lead: selecting whole units jointly with structure-preserving
compensation.** The existing positive chain supports asking: which retained set
best reconstructs the consumer under the actual Hamilton constraint, rather
than which isolated channels look similar or energetic? Compare a conditional
joint criterion against the existing pairwise/greedy masks, simple energy and a
strong block-selection baseline at the same real-parameter budget. Keep exact
producer realization, FIT-only selection and held-out reconstruction separate
from eventual classification/repair. Do not promise that better local fit gives
better task accuracy; several old pilots demonstrate that it need not.

A concrete mathematical starting point is the regularized structured regression
loss L(theta)=||Phi_H theta-y||^2+lambda||theta||^2. At its optimum, deleting a
coefficient group g has conditional quadratic cost
`theta_g^T ((G^-1)_gg)^-1 theta_g`, with G=Phi_H^T Phi_H+lambda I; sum output terms
when solving independently, for fixed data/regularization and positive-definite G.
This is a standard group OBS/Schur-complement idea
(Frantar2022OBC), not a novel formula. A candidate contribution must justify and
validate the Hamilton-coupled unit selection, accumulation across physical
layers and quality/cost trade-off beyond this known ingredient. Quaternion
MaxVol/CUR is another existing subset-selection tool (Kliushev2026QuaternionMaxVol),
not a neural-pruning method invented here. Sparse targeted searches did not
establish either priority or an exact prior implementation of our proposal.

Smallest proposed next pilot, **not launched by this review**: one existing
parent/site and one fixed retained width; compare FIT-selected whole-unit masks
under equal constrained refitting, then examine all held-out outcomes. Proceed
to a prespecified matched-repair replication only if the specific proxy/selection
hypothesis survives. No arbitrary quartet mixing, new parent training or algebra
grid is needed to start. Predeclare failure criteria and useful baselines first.

**Alternative: fair adaptive parameterization.** Rebuild one small Q/real/PHM
catalogue with the same activation objective, an exact-Q PHM warm start, finer
admissible widths and actual basis overhead included. Separate a strict budget
from any explicitly labelled+128coefficient sensitivity control. A local MSE gain
alone is insufficient: the failed PHM compression gate remains counterevidence.
Selective PHM capacity already has prior art (IbnAhad2026HypercomplexQuantization);
the new question must concern a specific validated selection/cost rule.

**Third option: compression under a fixed adaptation-data/compute budget.** Use
already pretrained teachers, distinguish access to labels from labels consumed
to train the teacher, and compare against strong reconstruction/distillation
controls. Account for calibration images, successful updates and parent cost.
The existing teacher-pseudo benefit is a lead, not a new SSL method or a claim
that compression beats competent scratch training at equal total resources.

### Literature and interpretation boundaries

Existing canonical sources rechecked in primary records: GRAIL2026 (Gram/ridge
compensation), He2017ChannelPruning (LASSO plus output reconstruction), and
IbnAhad2026HypercomplexQuantization (selective PHM replacement/reconstruction).
Also relevant existing entries: Kim2020, Frantar2022OBC, Liebenwein2021ALDS,
Frantar2022SPDY, Singh2026, Liu2019RethinkingPruning. These prevent claiming the
individual ingredients; they do not imply that every useful combination or
Q-specific scientific question is already answered.

New numerical-selection lead: Kliushev2026QuaternionMaxVol, author v1 abstract
and section outline inspected. It studies quaternion matrix CUR/MaxVol and
stability, not an established QNN-pruning application in the inspected material.
Its canonical BibTeX is manually curated from verified primary metadata;
raw export access failed and no publisher-download claim is made.
[Retrieval/verification limits](literature/exports/2026-11-29/portfolio/verification.json).
No systematic novelty survey, improved new method or IJCNN acceptance estimate
is established. An empirical/basic-research paper remains legitimate; the point
is to choose a resolved, useful question rather than require an algorithm at all costs.

### Important correction: prior test use

The older [Paper A final evaluation](../results/paper_a_final/REPORT.md) contains
333checkpoint evaluations on CIFAR's10,000official test images and EuroSAT's5400
held-out tiles. The EuroSAT prepared-split hash exactly matches the later grouping
protocol. CIFAR test had already been seen even before that older final study.
Thus saying the **entire project's test is unopened was incorrect**. Current
grouping/severity models have no test predictions, but this does not reset the
history of access to the same data. Old numerical records are preserved.
A later evaluation needs a frozen comparison and honest disclosure of this
history; it cannot be called the first blind holdout. This does not invalidate
all old results or automatically require a new dataset/training grid.

## Recent completed work

| Study | Record |
|---|---|
| Fixed-site CIFAR compression severity, 18 models / 30 epochs | [Report and interpretation](../results/cifar_grouping_severity/REPORT.md), [protocol](../results/cifar_grouping_severity/protocol.json), [audit](../results/cifar_grouping_severity/completion_audit.json) |
| Fixed-set repair, 18 models / 30 epochs | [Interpretation](../results/grouping_repair_curve/INTERPRETATION.md), [report](../results/grouping_repair_curve/REPORT.md), [audit](../results/grouping_repair_curve/completion_audit.json) |
| Component versus whole-unit selection, 18 models / 30 epochs | [Interpretation](../results/component_selection_study/INTERPRETATION.md), [report](../results/component_selection_study/REPORT.md), [audit](../results/component_selection_study/completion_audit.json) |
| Exact compact scratch, 6 models / 200 or 50 epochs | [Interpretation](../results/compact_scratch_study/INTERPRETATION.md), [report](../results/compact_scratch_study/REPORT.md), [audit](../results/compact_scratch_study/completion_audit.json) |
| Hamilton symmetry, projection and perturbation | [Mathematical note](HAMILTON_GROUPING_MATH.md), [finite checks](../results/hamilton_grouping_math/checks.json) |
| Repair trajectory/cost analysis | [Report](../results/repair_cost_analysis/REPORT.md), [summary](../results/repair_cost_analysis/summary.json) |
| Critical contribution review | [Review](PAPER_CRITICAL_REVIEW_2026-11-28.md), [read-only diagnostics](../results/paper_contribution_review_2026_11_28/diagnostics.json) |

## GPT/Claude review follow-up

The user-supplied model reviews are useful criticism, not independent human
validation. Their acceptance percentages were subjective and are not adopted.

| Requested improvement | State and remaining limit |
|---|---|
| Longer repair curves | Complete: common 30-epoch schedule, all saved endpoints. This differs from the historical three-epoch cosine recipe. |
| Component-level versus whole-unit selection | Complete: same physical architecture, repair and three source seeds; no consistent gain. Bounded search is not convergence. |
| Uncompressed parent and exact compact scratch baselines | Included: six parent references and six fresh compact models. Fresh versus inherited total compute/recipes differ. |
| Mathematical analysis | Checked explanatory symmetry/projection/bound and counterexample; no new-theorem claim. |
| Article and bibliography | Six-page checkpoint, 25 citations, concept/trajectory figures and build checks. Central contribution still needs work. |
| More seeds, random draws, compression levels | Conditional on the selected scientific claim; not an automatic grid. Three existing seeds share the original splits. |
| Final test for current grouping models | Not performed; earlier project studies evaluated both test sets. Freeze any new comparison and disclose prior access. |
| Independent human scientific review | Still required before submission. AI disclosure remains accurate. |

## ResNet and PHM studies

| Study | Documents |
|---|---|
| eurosat_grouping_fp32_replication (completed; corrected precision) | [Interpretation](../results/eurosat_grouping_fp32_replication/INTERPRETATION.md), [REPORT](../results/eurosat_grouping_fp32_replication/REPORT.md), [cross-dataset results](../results/eurosat_grouping_fp32_replication/CROSS_DATASET.md), [audit](../results/eurosat_grouping_fp32_replication/completion_audit.json) |
| eurosat_grouping_replication (failed before repair; precision mismatch) | [Failed report](../results/eurosat_grouping_replication/REPORT.md), [protocol](../results/eurosat_grouping_replication/protocol.json), [diagnostic](../results/eurosat_grouping_replication/precision_diagnostic.json) |
| grouping_exchange_pilot (completed; practical screen failed) | [Interpretation](../results/grouping_exchange_pilot/INTERPRETATION.md), [REPORT](../results/grouping_exchange_pilot/REPORT.md), [protocol](../results/grouping_exchange_pilot/protocol.json), [audit](../results/grouping_exchange_pilot/completion_audit.json) |
| grouping_bn_accuracy_control (completed) | [Interpretation](../results/grouping_bn_accuracy_control/INTERPRETATION.md), [REPORT](../results/grouping_bn_accuracy_control/REPORT.md), [protocol](../results/grouping_bn_accuracy_control/protocol.json), [audit](../results/grouping_bn_accuracy_control/completion_audit.json) |
| grouping_statistics_control (completed) | [Interpretation](../results/grouping_statistics_control/INTERPRETATION.md), [REPORT](../results/grouping_statistics_control/REPORT.md), [protocol](../results/grouping_statistics_control/protocol.json), [audit](../results/grouping_statistics_control/descriptive_summary.json) |
| grouping_initialization_control (completed) | [Interpretation](../results/grouping_initialization_control/INTERPRETATION.md), [REPORT](../results/grouping_initialization_control/REPORT.md), [protocol](../results/grouping_initialization_control/protocol.json) |
| grouping_mechanism_study (completed) | [REPORT](../results/grouping_mechanism_study/REPORT.md), [protocol](../results/grouping_mechanism_study/protocol.json), [audit](../results/grouping_mechanism_study/completion_audit.json) |
| resnet_component_reassembly_pilot (completed; continuation gate failed) | [REPORT](../results/resnet_component_reassembly_pilot/REPORT.md), [Plan](../results/resnet_component_reassembly_pilot/PROTOCOL.md), [completion audit](../results/resnet_component_reassembly_pilot/completion_audit.json) |
| phm_basis_compression_pilot (completed; continuation gate failed) | [Protocol](../results/phm_basis_compression_pilot/protocol.json), [REPORT](../results/phm_basis_compression_pilot/REPORT.md) |
| phm_initialization_pilot | [INTERPRETATION](../results/phm_initialization_pilot/INTERPRETATION.md), [REPORT](../results/phm_initialization_pilot/REPORT.md) |
| phm_resume_20261125 | [REPORT](../results/phm_resume_20261125/REPORT.md) |
| resnet20_baselines | [REPORT](../results/resnet20_baselines/REPORT.md) |
| resnet20_compression | [REPORT](../results/resnet20_compression/REPORT.md) |
| resnet20_key_replication | [seed_2027/REPORT](../results/resnet20_key_replication/seed_2027/REPORT.md), [seed_2028/REPORT](../results/resnet20_key_replication/seed_2028/REPORT.md) |
| resnet20_qstem_phm4_baseline | [REPORT](../results/resnet20_qstem_phm4_baseline/REPORT.md) |
| resnet20_replication_baselines | [seed_2027/REPORT](../results/resnet20_replication_baselines/seed_2027/REPORT.md), [seed_2028/REPORT](../results/resnet20_replication_baselines/seed_2028/REPORT.md) |
| resnet_structure_catalogue | [REPORT](../results/resnet_structure_catalogue/REPORT.md) |
| structure_catalogue_audit | [REPORT](../results/structure_catalogue_audit/REPORT.md) |

## Earlier studies and diagnostics

| Study | Documents |
|---|---|
| activation_sensitivity | [REPORT](../results/activation_sensitivity/REPORT.md), [magnitude_tanh/compression_curve/REPORT](../results/activation_sensitivity/magnitude_tanh/compression_curve/REPORT.md), [split_leaky_relu/compression_curve/REPORT](../results/activation_sensitivity/split_leaky_relu/compression_curve/REPORT.md) |
| block_analysis | [PROTOCOL](../results/block_analysis/PROTOCOL.md), [REPORT](../results/block_analysis/REPORT.md) |
| bn_compression | [PROTOCOL](../results/bn_compression/PROTOCOL.md), [REPORT](../results/bn_compression/REPORT.md) |
| centered_maps_pilot | [REPORT](../results/centered_maps_pilot/REPORT.md) |
| component_reassembly_diagnostic (synthetic only) | [REPORT](../results/component_reassembly_diagnostic/REPORT.md), [protocol](../results/component_reassembly_diagnostic/protocol.json) |
| cifar_cnn | [PROTOCOL](../results/cifar_cnn/PROTOCOL.md), [REPORT](../results/cifar_cnn/REPORT.md) |
| cnn_compression | [PROTOCOL](../results/cnn_compression/PROTOCOL.md), [REPORT](../results/cnn_compression/REPORT.md), [block_analysis/REPORT](../results/cnn_compression/block_analysis/REPORT.md) |
| cnn_multiseed | [PROTOCOL](../results/cnn_multiseed/PROTOCOL.md), [REPORT](../results/cnn_multiseed/REPORT.md), [seed_2027/REPORT](../results/cnn_multiseed/seed_2027/REPORT.md), [seed_2028/REPORT](../results/cnn_multiseed/seed_2028/REPORT.md) |
| compression_curve | [REPORT](../results/compression_curve/REPORT.md) |
| compression_curve_eurosat | [REPORT](../results/compression_curve_eurosat/REPORT.md) |
| compression_curve_eurosat_refinement | [REPORT](../results/compression_curve_eurosat_refinement/REPORT.md) |
| compression_curve_refinement | [REPORT](../results/compression_curve_refinement/REPORT.md) |
| direct_consumer_pilot | [REPORT](../results/direct_consumer_pilot/REPORT.md), [gap_diagnostic/REPORT](../results/direct_consumer_pilot/gap_diagnostic/REPORT.md) |
| direct_consumer_replication | [REPORT](../results/direct_consumer_replication/REPORT.md) |
| eurosat_compression | [REPORT](../results/eurosat_compression/REPORT.md) |
| finetune_compression | [REPORT](../results/finetune_compression/REPORT.md) |
| group_scalar | [FAILED_CHECKS](../results/group_scalar/FAILED_CHECKS.md), [PROTOCOL](../results/group_scalar/PROTOCOL.md), [REPORT](../results/group_scalar/REPORT.md) |
| hard_forward_grouping | [REPORT](../results/hard_forward_grouping/REPORT.md) |
| internal_merging | [REPORT](../results/internal_merging/REPORT.md) |
| internal_replication | [REPORT](../results/internal_replication/REPORT.md) |
| learned_grouping | [INTERRUPTED](../results/learned_grouping/INTERRUPTED.md), [PROTOCOL](../results/learned_grouping/PROTOCOL.md) |
| learned_grouping_compression | [REPORT](../results/learned_grouping_compression/REPORT.md) |
| learned_grouping_pilot | [PROTOCOL](../results/learned_grouping_pilot/PROTOCOL.md), [REPORT](../results/learned_grouping_pilot/REPORT.md) |
| multisource_compensation | [REPORT](../results/multisource_compensation/REPORT.md) |
| no_bn_pilot | [REPORT](../results/no_bn_pilot/REPORT.md) |
| paper_a_bn | [REPORT](../results/paper_a_bn/REPORT.md) |
| paper_a_evidence | [RECOVERY](../results/paper_a_evidence/RECOVERY.md), [REPORT](../results/paper_a_evidence/REPORT.md) |
| paper_a_final | [REPORT](../results/paper_a_final/REPORT.md) |
| phase0 | [FEASIBILITY](../results/phase0/FEASIBILITY.md) |
| pseudolabel_repair | [REPORT](../results/pseudolabel_repair/REPORT.md) |
| qnn_compression_review | [REPORT](../results/qnn_compression_review/REPORT.md) |
| quaternion_merging | [DIAGNOSTIC_REPORT](../results/quaternion_merging/DIAGNOSTIC_REPORT.md), [REPORT](../results/quaternion_merging/REPORT.md) |
| rgb_pilot | [PROTOCOL](../results/rgb_pilot/PROTOCOL.md), [REPORT](../results/rgb_pilot/REPORT.md) |
| routing_bn_diagnostic | [REPORT](../results/routing_bn_diagnostic/REPORT.md) |
| ssl_compression_pilot | [REPORT](../results/ssl_compression_pilot/REPORT.md) |
| structure_control | [REPORT](../results/structure_control/REPORT.md) |
| structure_cost_study | [REPORT](../results/structure_cost_study/REPORT.md) |
| tail_compensation_pilot | [REPORT](../results/tail_compensation_pilot/REPORT.md) |
| trainable_maps_pilot | [REPORT](../results/trainable_maps_pilot/REPORT.md) |

## Method and literature context

- [Structural hypotheses and compensation equations](STRUCTURE_HYPOTHESIS.md)
- [Input encoding review](INPUT_ENCODING_REVIEW.md)
- [Learned-grouping novelty audit](LEARNED_GROUPING_NOVELTY_AUDIT.md)
- [Literature index](../LITERATURE.md) and [full prior-art audit](archive/LITERATURE_2026-11-07.md)

The frozen historical summarizer can regenerate an older narrative at this
path; it is not a live-state monitor. Previous narrative versions are in Git
history. Do not use their old queue/launcher descriptions as current instructions.

## Documentation cleanup

Nine completed-study DEVELOPMENT.md notes were removed on December 2 after
retaining essential failures/provenance in the study reports. Machine-readable
checks, readiness, protocols, numerical sources and results are unchanged.
The dated portfolio inventory above describes its original snapshot, including
those prose files. Their exact original bytes are available in Git at commit
`8b8541b`; historical inventory hashes can be reproduced from that revision.
