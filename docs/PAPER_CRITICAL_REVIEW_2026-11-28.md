# Critical scientific review of the current IJCNN candidate

2026-11-28. User request: assess whether the current contribution is strong enough,
explicitly allowing the answer "not yet" and continued research. This is an agent
self-review of the actual revised draft and evidence, not independent human
peer review, a conference decision or an acceptance probability. Basic/explanatory
research is judged on its scientific contribution; a useful new algorithm or an
accuracy gain is **not** required.

Scope clarification 2026-11-29: this verdict concerns the grouping manuscript,
not every research line in the repository. The later
[portfolio assessment](RESEARCH_STATUS.md#cross-line-portfolio-review-2026-11-29)
reopens the lead topic. Statements below about an unopened final test refer
to the current grouping models: older Paper A already evaluated both test sets,
including the same EuroSAT split. No global never-seen-test claim is valid.

## Verdict and decision

**I would currently lean weak reject on contribution/significance, despite good
technical care.** This is an assessment, not a prediction of the IJCNN outcome.
The study contains reusable evidence and sensible controls, but its central
explanatory result is not yet sufficiently distinguished from known properties
of structured parameterization and adaptation. The remaining issue is not just
writing, missing test evaluation or adding two seeds.

Decision: **continue research before a final test freeze**. Keep this draft as a
checked checkpoint. Identify a central measurable hypothesis and a discriminating
result; do not launch another large grid or end the broader IJCNN objective.

## What is scientifically sound and worth preserving

- Retained scalar information, fixed-feature Hamilton reconstruction and actual
  compact realization are correctly separated; compact parameter counts are real.
- The common 30-epoch repair trajectories resolve a substantial criticism of
  the earlier short-repair study. Initial penalties largely recover, with a
  residual EuroSAT gap and different CIFAR accuracy/CE rankings.
- The changing-set component comparison includes a simple energy baseline,
  intact answers, real mixed candidates, matched compact size and matched repair.
  Its mixed/negative result is honestly reported.
- Exact compact scratch is a proper missing baseline, with primary/secondary
  endpoints and budget differences disclosed. Implementation/resume/hash audits
  support correctness of the measured procedures.
- Initialization and statistics controls block stronger semantic claims. Negative
  results and limitations are not hidden.

These strengths give a reliable platform for further work. They do not by
themselves determine originality or significance.

## Major issue 1: distinguish a fixed-feature family from the full student family

For fixed teacher features X and fixed output coordinates, the constrained
sets H(PX) genuinely depend on P. The unsigned input-only symmetry proof is a
correct explanation of this local problem. It is unsurprising that arbitrary
mixing makes exact teacher reconstruction harder under Hamilton constraints.

After compilation, however, **all grouping variants in one setting use the same
compact network parameterization**. The source grouping is used to initialize
kernels and BN state, then disappears from deployed inference. The repair
optimizer receives all model parameters, without a permanent source-channel
assignment constraint. Consequently, allowing arbitrary final weights gives
the same full compact hypothesis class for intact, mixed, selected and scratch
conditions. This does not equate their initial functions, optimization paths or
finite-budget outcomes.

Read-only checks confirm identical state keys, shapes and dtypes for all 21
initial checkpoints in each setting (42 total), complemented by source inspection
of compile_block, install_pair and the repair optimizer. No forward pass was
needed. See [diagnostics](../results/paper_contribution_review_2026_11_28/diagnostics.json).

Implication: the elementary fixed-feature obstruction is not a theorem about an
irreducible post-repair performance gap. Likewise the EuroSAT scratch result is
a useful attainment control, but "a repaired score is not a capacity ceiling"
is a weak central discovery once the shared full architecture is explicit.
The more interesting unanswered question is the mechanism of path dependence.

## Major issue 2: we have not identified a learned group-specific property

Initialization penalties are expected from the shared structural constraints.
Statistical interventions qualify native trained-minus-initial amplification,
but standardization recomputes the teacher targets and does not match covariance,
sparsity or higher moments. These experiments do not establish that learning
creates or fails to create a particular group-specific organization under an
otherwise fixed task. Nor do the current grouping experiments remove Hamilton
multiplication or provide a matched causal QNN-versus-real comparison.

"Damage does not prove semantics" is a valid methodological caution, but we
have not shown a concrete published assertion of indivisible semantic hidden
quartets that these results refute. Do not manufacture such an assertion from
the general discussion of weight sharing/inductive biases in
Comminiello2024InductiveBiases. The paper needs a positive, measurable research
target, not only limitations on an overly strong interpretation.

## Major issue 3: the remaining findings have strong generic precedents

| Current proposed finding | Nearest existing context | What is still missing |
|---|---|---|
| Hamilton grouping constrains reconstruction. | Comminiello2024InductiveBiases; standard matrix/block structure; Vecchi2020 uses quaternion-aware compression. | A nontrivial quantitative consequence or distinctive learning-dependent effect. |
| Feature MSE and refitted output MSE can rank models differently. | He2017ChannelPruning; Kim2020; the ordinary least-squares counterexample in our own note. | Evidence explaining a specifically relevant mechanism or a useful prediction beyond generic compensation. |
| Repairability does not establish informational equivalence. | Bansal2021ModelStitching and especially Smith2025FunctionalAlignment. | A clear distinction from this prior interpretational work, not the same warning applied to a new family alone. |
| Fresh small-network training can rival or beat inherited pruning. | Liu2019RethinkingPruning. | A mechanism or boundary specific to these structured representations; the existence of a scratch comparator is not novelty. |
| Training affects optimization behavior in QNNs. | BillCox2024LossSurfaces. | A measured explanatory property rather than only final quality differences between protocols. |

Smith2025FunctionalAlignment is already canonical and directly relevant to the
interpretational headline, but absent from the current printed citation subset.
It should be substantively engaged if that headline is retained. These are
overlapping ideas, not proof an exact duplicate of our entire design exists.

The symmetry characterization and perturbation bound improve precision. They
are elementary arguments; the bound is not evaluated as an informative predictor
on the actual compact models, and fixed-consumer assumptions do not explain
all observed refitting/repair outcomes. No novel theorem has been established.

## Major issue 4: negative search is not a converged alternative-grouping result

The search did give mixed candidates a real opportunity: across six sites it
cached 854 CIFAR candidates (394 with mixed quartets) and 978 EuroSAT candidates
(448 with mixed quartets). These caches combine policy evaluations per site;
they are not independent model seeds or exhaustive coverage.

But 11/18 CIFAR and 13/18 EuroSAT component-search starts accepted an improving
move in their third and final permitted round: **24/36 starts stopped at the
budget limit while still accepting improvement**. This does not prove that
another round would improve, or that a better mixed solution exists. It does
rule out treating the negative outcome as evidence of search convergence.

For the initial energy start at every late site, the enumerated move-category
counts were 256 unit substitutions, 4096 scalar replacements and 2016 swaps,
versus 12 proposed evaluations that round. Categories can overlap, so the sum
is not an asserted number of distinct global candidates. More importantly,
selection scores local reconstruction and teacher KL **before** supervised
repair, while the reported quality endpoint follows 30 epochs of task training.
A pre-repair criterion can prefer intact solutions without identifying which
initialization would be best after adaptation. Larger searches alone are not
recommended until that scientific objective is clear.

## Major issue 5: setting and optimization effects are not isolated

CIFAR and EuroSAT differ in architecture/depth, encoding, compression fraction
and training recipe. Observing different residual gaps does not identify which
factor causes them or yield a general rule. Scratch uses competent source-anchored
200/50-epoch recipes; inherited repair uses a different 30-epoch low-LR recipe.
The comparison is honest but cannot determine whether inherited group geometry,
learning rate, schedule, horizon or their interaction explains the gap. Marked
CIFAR scratch CE endpoint dependence further limits any broad optimization claim.

These are not reasons to discard the measurements. They prevent using them as
a resolved causal explanation of what quaternion grouping contributes.

## Confirmation gaps versus contribution gaps

Three source parents, one full-network mixed draw per policy and already explored
1000-image validation splits limit robustness and final inference. Test evaluation,
additional draws or parents may strengthen a chosen claim. **They do not by
themselves supply the missing explanatory contribution.** A new method is also
not mandatory: an informative identified mechanism, quantitative prediction or
counterexample to an actual substantive claim could suffice as basic research.

## What would change this verdict

One central outcome needs to distinguish credible competing explanations beyond
the structural identities already known. Candidate scientific gaps to formulate
next (not experiments authorized by this review):

1. Define a measurable training-associated group property, with a control that
   preserves the relevant task or explicitly identifies the changed estimand.
   Test whether it exceeds an architectural/statistical baseline.
2. Explain a recovery difference through a prespecified mechanism or predictor
   rather than comparing final scores under different recipes. Include a matched
   grouping-preserving reference and an outcome that can falsify the explanation.
3. If pursuing regrouping as a method, distinguish pre-repair fit quality from
   adaptation-aware quality; define a fair prospective comparison before simply
   increasing the number of search rounds.

These are requirements for the next shortlist, not claims of novelty or a menu
to execute simultaneously. Do not reopen Hamilton-versus-random-algebra grids.
Keep the current mathematical/empirical controls as supporting evidence for the
next central hypothesis. Final test remains unopened while that choice is made.

## Review provenance

The historical read-only diagnostic (source retained in Git at `dc96482`)
records hashes of the reviewed draft/PDF, relevant sources, summaries, search
records and saved initial states. It performs no model forward pass, refit,
training, new search, or official-test access. Old reports/protocols/results were
not altered by that review. The reviewed six-page manuscript is now retained
in Git history, rather than as another working-tree draft.

Primary-source checks used existing canonical entries:
Comminiello2024InductiveBiases (author preprint sections on weight sharing,
https://arxiv.org/html/2405.07024v1), Liu2019RethinkingPruning (author abstract,
https://arxiv.org/abs/1810.05270), Smith2025FunctionalAlignment (official abstract,
https://proceedings.mlr.press/v267/smith25a.html), Bansal2021ModelStitching
(official abstract, https://proceedings.neurips.cc/paper/2021/hash/01ded4259d101feb739b06c399e9cd9c-Abstract.html).
Other comparisons rely on earlier recorded primary-source scopes, not a new
systematic full-paper review. No new reference or BibTeX download is claimed.
Additional search leads with inaccessible OpenReview records were not used to
establish the verdict or inserted as unverified canonical citations.

## Follow-up: user-supplied Claude Opus review

Received 2026-11-28. This is a response to the supplied review, not independent
peer review or a new source search. The review's 50--55% acceptance estimate is
subjective and is not adopted as a calibrated probability.

Accepted editorial points: lead with the measured recovery, report the negative
component-selection result directly, shorten repeated qualifications and move
update counts/seed offsets to repository records. Keep assumptions next to
claims that require them, even if general limitations are consolidated.
The proposed question-style title is consistent with the exploratory scope.

Important qualification: a penalty at initialization shows that learning is not
necessary for a grouping penalty. It does not establish that the entire trained
penalty is architectural or that no learned group-specific organization exists.
Likewise, the EuroSAT scratch comparison is an attainable-performance control
under different optimization recipes, not identification of a causal mechanism.
The review's stronger wording must not replace these distinctions.

CIFAR is a mild whole-model parameter-reduction setting. Its small final gaps
are descriptive; neither equivalence nor significance follows from comparing
them with an individual accuracy's binomial standard error. Conditions use the
same images and source parents, so differences require paired analysis, with
training-seed uncertainty distinguished from image-sampling uncertainty.

Candidate next pilot: stronger CIFAR compression within the same architecture
family, holding the grouping/repair comparison fixed and reporting actual
whole-model real trainables. This could test whether recovery gaps depend on
compression severity without the CIFAR/EuroSAT setting confound. It is a
candidate for the existing hypothesis-selection step, not an authorized sweep
or a promised positive result; check feasibility and freeze its protocol first.

Official-test confirmation is necessary for final reporting but does not by
itself resolve the contribution gap. Current validation exploration remains
separate from a frozen confirmatory evaluation. No test access, training,
manuscript rewrite or new experiment was performed in this review response.
