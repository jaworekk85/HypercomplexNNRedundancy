# Experiment report index

Updated: 2026-11-28. Use [CURRENT.md](CURRENT.md) for current state and
[PLAN_IJCNN2027.md](PLAN_IJCNN2027.md) for next decisions. This index replaces
duplicate manuscript evidence/review checklists; detailed reports stay beside results.

The [contribution matrix](PAPER_CONTRIBUTION_2026-11-28.md) records manuscript
claims. The later [critical review](PAPER_CRITICAL_REVIEW_2026-11-28.md) recommends
continued research before final test. A completed checklist is not a strong
scientific contribution by itself. Historical report claims retain their own
scope, seeds, data access, failed checks and limitations.

## Recent completed work

| Study | Record |
|---|---|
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
| Final test | Deferred until a credible claim and frozen protocol/split-access audit; official test unopened. |
| Independent human scientific review | Still required before submission. AI disclosure remains accurate. |

## ResNet and PHM studies

| Study | Documents |
|---|---|
| eurosat_grouping_fp32_replication (completed; corrected precision) | [Interpretation](../results/eurosat_grouping_fp32_replication/INTERPRETATION.md), [REPORT](../results/eurosat_grouping_fp32_replication/REPORT.md), [cross-dataset results](../results/eurosat_grouping_fp32_replication/CROSS_DATASET.md), [audit](../results/eurosat_grouping_fp32_replication/completion_audit.json) |
| eurosat_grouping_replication (failed before repair; precision mismatch) | [Failure/development](../results/eurosat_grouping_replication/DEVELOPMENT.md), [protocol](../results/eurosat_grouping_replication/protocol.json), [diagnostic](../results/eurosat_grouping_replication/precision_diagnostic.json) |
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
