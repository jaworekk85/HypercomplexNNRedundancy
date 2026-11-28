# Exact compact Hamilton networks trained from scratch

## Hypothesis

Directly training the exact compact Hamilton architectures may match, exceed or trail inherited-and-repaired models. This established baseline tests the practical value of inheritance; no gain, semantics or novelty is assumed.

## Scope

Exactly six fresh models, same compact architecture and actual real parameter counts as the preceding grouping/selection studies. CIFAR input(0,R,G,B), EuroSAT(NIR,R,G,B), copied architecture conventions including scalar BN/split ReLU/dropout, but zero inherited values. SGD200ep and AdamW50ep recipes anchored to existing source models, not the weak low-LR30ep repair recipe. No hyperparameter search, extra seeds, ratios, algebras or test inference.

## Evaluation

Primary fixed final epoch200CIFAR/50EuroSAT accuracy and CE, all seeds and means, compared descriptively with existing30ep repaired conditions. Secondary minimum validation CE over epochs1..final is prespecified and explicitly labeled; initial epoch is not eligible. Save per-example validation/CHECK predictions and exact reload snapshots. Neither horizon nor checkpoint is chosen after outcomes. Same architecture does not imply equal total compute. Count parent training, selection/refitting and repair separately; report attempted/successful AMP updates and all skips. Previously explored validation is not blind evidence; no significance/equivalence/new-method claim.

## Checks

Before freeze: both exact state-dict shapes and native checkpoint forward replay, no source checkpoint in fresh_model, matching parameter counts, all-component gradients/updates on discarded fresh copies, deterministic SGD and AdamW interrupted/resumed trajectories with dropout/BN, snapshot recovery and completed resume. Inherit/check all predecessor hashes, explicit raw EuroSAT files, code/config versions. During run: per-case audit, epoch snapshots and final hash audit. Failures retained; no automatic recipe change.

## Resume

Atomic completed-epoch model/optimizer/scheduler/AMP/RNG checkpoints. STOP file checked between batches; partial epoch restarts from last completed checkpoint. Recover requested completed-epoch snapshot after callback interruption. Shared compression runner lock. Completed cases are hash-checked and final logits replayed before reuse. Sources/config frozen after readiness and before scientific training.

Recipe: CIFAR SGD200ep (lr0.1, momentum0.9, five-epoch warmup, decay at100/150); EuroSAT AdamW50ep (lr0.001, epoch-wise cosine to0.00001). Initialization seed=source seed+120000; training/order/augmentation use source seed and recorded offsets. No pretrained tensors.

Cost: six models, 248100 attempted updates (3*200*375+3*50*154). Source-parent training and selection/repair costs are additional on the inheritance side; this is not compute-matched. Final checkpoint primary; minimum validation-CE checkpoint secondary, not a replacement after outcomes.

Prior art: Liu2019RethinkingPruning, He2016ResNet, GaudetMaida2018DeepQuaternion, Vecchi2020, Singh2026; canonical references.bib.
