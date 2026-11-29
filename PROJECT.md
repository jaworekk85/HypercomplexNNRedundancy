# Scientific scope

Updated: 2026-11-28. Start with [docs/CURRENT.md](docs/CURRENT.md).
The initial November 2 plan and superseded schedules are available in Git history.

## Objective

Understand internal redundancy and multicomponent organization in quaternion
neural networks, and their consequences for structural compression and adaptation.
The intended venue is IJCNN 2027. An informative basic-research result is valid;
a new compression algorithm or accuracy gain is not mandatory. A distinctive,
well-supported scientific conclusion remains necessary.

## Research questions and hypotheses

- Which retained whole quaternion units jointly support accurate reconstruction
  under the deployed layer's actual structural and parameter constraints?
- When does structure-preserving compensation help, and can a validated
  data/geometry-aware rule improve selection or allocation at a fixed real budget?
- When is a flexible Q/real/PHM parameterization worth its stored coefficients
  under fair fitting and a common budget?
- How does learned activation organization differ from constraints already
  present at initialization or induced by Hamilton weight sharing?
- When do whole-unit and individual-component selection differ at the same
  actual compact architecture size?
- Which observed effects come from fixed-feature representability, inherited
  initialization, activation statistics or finite adaptation budgets?

These are questions, not findings. Candidate hypotheses must predict a
measurable difference from plausible alternatives and have a stated failure
condition. The current evidence does not establish semantic quaternion entities,
a consistently better pruning method or general quaternion-versus-real superiority.
See the [cross-line assessment](docs/RESEARCH_STATUS.md#cross-line-portfolio-review-2026-11-29)
and [grouping-draft review](docs/PAPER_CRITICAL_REVIEW_2026-11-28.md).

## Scope boundaries

Use small, auditable studies and existing CIFAR-10/EuroSAT evidence before
expanding. Real-valued and PHM controls can answer a specific comparison;
this is not a search across arbitrary multiplication tables or new algebras.
Do not drift into Hamilton-versus-random-algebra experiments. Changes in group
membership within Hamilton networks do not remove quaternion algebra.

## Experimental requirements

1. Read [LITERATURE.md](LITERATURE.md) before new methods; use keys from the
   canonical [references.bib](references.bib). Never assert priority without evidence.
2. Confirm quaternion parameters are tracked, receive gradients and change
   after an optimizer step. Check the actual framework/version combination.
3. Keep hypotheses, measurements and interpretations separate. Report failed
   checks, interrupted runs, negative outcomes and limitations accurately.
4. Record software versions, seeds, devices, split access and input/source hashes.
   Registered numerical modules and configurations are immutable; add new ones.
5. Distinguish real trainable parameters, quaternion units, stored coefficients,
   masked sparsity and physical compact-architecture savings.
6. Compare fair controls at the relevant actual budget. Count source training
   separately from repair; fresh-training and inherited recipes need not match
   but their costs and endpoints must be explicit.
7. Separate local feature reconstruction, whole-network accuracy and adaptation.
   A projection bound on fixed features is not a capacity bound after retraining.
8. Use held-out data and prespecified endpoints. Validation has been explored;
   freeze a credible comparison and audit split access before final evaluation.
   Earlier studies used both test sets; no global unopened-test claim is valid.

## Evidence and implementation provenance

[RESEARCH_STATUS.md](docs/RESEARCH_STATUS.md) indexes completed studies and
review responses. Keep the present manuscript as a checkpoint while research
continues. Additional experiments require a discriminating question, not an
attempt to force a positive result.

Phase 0 evaluated KHNN / HypercomplexKeras compatibility, including variable
tracking; its failures and the tested local quaternion implementation remain
in [the feasibility record](results/phase0/FEASIBILITY.md). Preserve upstream
credit (`NiemczynowiczKycia2025`, `NiemczynowiczKycia2026`) and license notices.
Do not repeat the initial environment/library phase without a concrete need.
