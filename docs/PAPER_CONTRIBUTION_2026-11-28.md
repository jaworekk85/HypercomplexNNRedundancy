# Contribution and evidence after the completed review-response studies

Date:2026-11-28. This supersedes the provisional contribution statement in the
2026-11-26audit. Canonical references:root references.bib. The user authorized
this assessment and integration into the six-page IJCNN draft, not further
training, final test inference or submission. Basic explanatory value is a valid
objective; a new pruning method or immediate practical benefit is not required.

## Research question

What does sensitivity to hidden-channel grouping reveal about a quaternion
network under structural compression, after distinguishing retained scalar
information, Hamilton map constraints, physical realization and adaptation?

All main students retain Hamilton multiplication. This is not an experiment
removing quaternion algebra or a general QNN-versus-real-network comparison.
Different mechanisms can coexist; the comparisons are not a complete causal
decomposition or an exhaustive partition of explanations.

## Hypotheses, measured evidence and allowed interpretations

| Question / tempting inference | Measured or proved evidence | Supported conclusion and boundary |
|---|---|---|
| Preserving the scalar set preserves the representable map family. | Input-only unsigned permutations preserve the entire fixed-output Hamilton family iff they reorder intact units with roles unchanged; arbitrary mixing need not. Unrestricted dense inverse-permutation control preserves fits. | Channel information and Hamilton realizability are distinct. Standard explanatory linear algebra, not a claimed novel theorem. Sample-specific extra symmetries can exist. |
| Sensitivity to broken groups establishes learned quaternion entities. | Mixing penalties exist at initialization. Positive trained-minus-initial increments after BN plus marginal standardization remain6/12CIFAR and4/12EuroSAT, versus12/12and11/12native. | Damage alone does not identify learned semantics; native training amplification is not robust to these interventions. Standardization changes targets and does not isolate all statistics. |
| Closer producer features guarantee better fitted downstream reconstruction. | Producer fitting improves CHECK feature MSE12/12times but subsequent consumer CHECK MSE worsens4/12times. Physical projection can improve or worsen consumer fit versus exact teacher features. | Feature similarity and refitted output quality are different criteria; no nonnegative producer-plus-consumer MSE decomposition. Fixed-consumer bounds do not guarantee a ranking after consumer refitting. |
| Short-repair accuracy gaps reflect a permanent grouping requirement. | Under a common30epoch schedule, CIFAR role/free gaps fall8.20/9.90to0.33/0.33pp; mean final CE slightly favors mixed models. EuroSAT gaps fall21.30/29.33to2.37/2.13pp, with CE favoring intact. | Large initial penalties partly recover; residual size and metric ranking differ across settings. Not equivalence on CIFAR or permanent irreducibility on EuroSAT. |
| Component-level flexibility consistently improves compact compression. | Required changing-set search versus matched whole-unit search yields+0.37ppCIFAR/-0.20ppEuroSAT; versus unit-energy baseline+0.17/+0.03pp. All selected CIFAR quartets remain intact. | No consistent useful component-regrouping gain under this bounded heuristic; no global optimum or impossibility theorem. Local mixed groups remain possible on EuroSAT. |
| A repaired model's score is a capacity ceiling of its compact architecture. | Exact compact scratch final means90.70%CIFAR/96.27%EuroSAT, versus intact repaired91.33%/94.80%. Scratch-selected means91.20%/96.60%; scratch final CIFAR CE depends strongly on endpoint. | EuroSAT scratch is a counterexample to treating the tested repaired score as an architecture-wide ceiling. Different recipes/horizons prevent attributing the difference uniquely to initialization/grouping or claiming compute-matched superiority. |

These are falsified or qualified **inferences**, not claims that all underlying
mechanisms have been causally identified. The measured unit is a source parent;
draws/sites/epochs are repeated conditions, not independent replications.

## Closest literature and the actual distinction

Descriptions are limited to inspected versions/passages, not systematic proof
of absence. Metadata/export checks are in the existing literature records.

| Canonical keys | Established contribution | Our narrower empirical addition / what is not new |
|---|---|---|
| Comminiello2024InductiveBiases; BillCox2024LossSurfaces | Hypercomplex inductive-bias framework; explanatory empirical study of quaternion loss surfaces. | Controlled hidden grouping under actual compression, initialization/statistics and recovery. The value of basic QNN research or the existence of algebraic constraints is not new. |
| Vecchi2020; Chaudhary2024; Singh2026 | Quaternion sparsity/pruning, retraining and distillation; Vecchi includes componentwise penalties. | Hold scalar retention fixed to isolate assignment, then explicitly change retention in a separate comparison. No first quaternion pruning/componentwise processing/fine-tuning claim. |
| PoppelbaumSchwung2025TimeCompression | Component-versus-magnitude pooling can retain components from different temporal positions. | Hidden-channel reassignment plus compact upstream/downstream Hamilton compilation. No claim to invent operating on individual quaternion components. |
| He2017ChannelPruning; VieiraValle2022ELM; Kim2020 | Reconstruction/refitting, hypercomplex least squares, neuron compensation under nonlinear conditions. | Measure exact-feature/physical/refitted-output discrepancies in this compression intervention. Ridge, projection, Lipschitz bounds and refitting are standard tools. |
| Wang2019FLGC; Zhang2021StructuredShuffle; Martinez2021PermuteQuantizeFineTune | Learned grouping, shuffling and permutation exchanges for compression. | Separate matched-size unit/component search with intact answers allowed; result is mixed/negative. No new local-search solver. |
| Liu2019RethinkingPruning | Exact compact scratch training is an established baseline in structured pruning. | Demonstrate the distinction between repaired performance and capacity in the tested Hamilton models, with checkpoint/recipe boundaries. No generic novelty for scratch-versus-pruning. |
| Bansal2021ModelStitching; Jordan2023REPAIR | Functional stitching and recovery from representation/statistics transformations. | Grouping constraints on both physically compact layers with recovery-budget curves. Recovery alone does not establish original representations were equivalent. |

## Proposed paper claim

> In the tested compressed Hamilton networks, sensitivity to hidden grouping
> cannot by itself establish learned quaternion entities or an architectural
> performance ceiling. Exact-feature reconstruction, compact realization and
> subsequent adaptation must be distinguished: their measured rankings and
> recovery patterns differ, while changing-set search provides no consistent
> advantage over whole-unit selection.

The candidate contribution is the linked empirical evidence separating these
interpretations, supported by precise elementary mathematics. It is not a new
algorithm, universal theory of quaternion benefits, fully identified mechanism,
systematic priority result or an assertion of sufficient IJCNN/TNNLS novelty.

## Manuscript integration

- Replace the short-repair headline with the new common30epoch trajectories,
  retaining the fact that historical3epoch cosine used a different schedule.
- Add changing-set selection and exact compact scratch, including energy baseline,
  all primary endpoints/CE, and separately labeled scratch validation-selection.
- Include a compact symmetry proof and fixed-consumer error bound. Preserve the
  projection/refit reversals and initialization/statistics controls.
- Keep conceptual grouping and full-trajectory figures. Move synthetic existence
  examples and obsolete pilot grids to the repository evidence map; keep their
  implications and relevant counterevidence in the text.
- Do not imply scalar selections are fixed across the entire paper, that all
  accuracy/CE rankings agree, or that architecture matching is compute matching.
- Continue to report explored validation/CHECK and absent final-test evidence.
  Test audit/freeze and human author review remain prerequisites to submission.

## Primary-source recheck and limits

Rechecked2026-11-28: Comminiello author abstract
https://arxiv.org/abs/2405.07024; Poppelbaum preprintv2sectionVI-B3
https://arxiv.org/html/2403.11722v2; Singh preprintv1sectionsIII/IV
https://arxiv.org/html/2510.21388v1; Liu author abstract
https://arxiv.org/abs/1810.05270. Vecchi and other rows rely on the previously
recorded primary-source inspections in the2026-11-26contribution audit and
2026-11-25literature exports; no new full-paper checks are claimed for them.
Published Singh metadata remains2026TASLP; preprint/final text identity is
unverified. No new reference is introduced or BibTeX download claimed. The
paper retains verified canonical entries. This is a bounded contribution
assessment, not a systematic literature review or an acceptance forecast.
