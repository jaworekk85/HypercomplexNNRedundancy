# Scratch-baseline checks before scientific training

2026-11-28. User authorized steps1,2,3sequentially. Steps1and2were completed
before preparation of this six-model baseline. No official test forward pass.

## Specification

Fresh exact compact Hamilton architectures:232266real trainables on CIFAR,
44794on EuroSAT. Source-anchored SGD200epochs / AdamW50epochs. Fixed final
epoch is primary; minimum validation CE from epochs1..final is a separately
labeled secondary checkpoint. This comparison matches architecture, not total
training compute. Fresh initialization uses seed+120000; order/augmentation use
the registered source-seed streams. No pretrained values initialize a scratch run.

## Measured technical checks

- Six focused CPU tests passed manually(8.80s)and in formal preflight(5.82s):
  exact compact architecture shape/forward checks, SGD and AdamW partial-epoch
  interruption replay with dropout/BN/RNG/optimizer/schedule, completed replay,
  rejected recipe/corrupt snapshot, and completed-epoch snapshot recovery.
- Both full compact CUDA models passed discarded-copy audits: every tracked
  parameter updated, and all four components in every quaternion layer had
  finite gradients and nonzero updates. Scratch models themselves are unchanged.
- All six source-native compact checkpoints load with identical state shapes.
  A supplementary independent check replayed all validation and CHECK logits
  bitwise exactly against saved pre-repair predictions, including labels.
- Both optimizer recipes also passed synthetic CUDA AMP interrupted/resumed
  trajectories: final and validation-selected states and histories are exact
  apart from wall time. These are technical synthetic checks, not scientific
  six-model training. Their temporary artifacts remain in the recorded cache.
- The frozen protocol covers875unique source/input hashes, including inherited
  dependencies, exact-architecture examples and explicit prepared EuroSAT data.
  Six-model protocol/readiness were frozen before scientific launch.
- Free disk at preflight:721093672960bytes. RTX4070LaptopGPU, Python3.10.11,
  Torch2.6.0+cu124, NumPy2.2.6. Sources and exact versions are in protocol.json.

Training-only estimates:25.98s/CIFAR epoch,4.70s/EuroSAT epoch,16292s total
(4.53hours). This short discarded benchmark excludes augmentation overhead,
evaluation/checkpoint costs and possible thermal changes; wall ETA5--6hours is
provisional. There will be248100attempted updates; successful AMP updates may
differ and are reported explicitly. Snapshot reload checks preserve all RNG.

## Limits and failures

No scratch-preflight test failed. The CPU and synthetic CUDA checks do not prove
every possible GPU interruption can replay across hardware/library changes.
Sources/configuration must remain frozen; a numerical failure is reported rather
than triggering a silent recipe change. Native-checkpoint values were loaded
only into discarded architecture-replay models, never the fresh training models.
This is anchored to the source recipe rather than an exact replay of its trainer:
the old EuroSAT first batch used an in-training FP32 audit, whereas the new
trainer audits a discarded copy and uses AMP throughout scientific training.

The mathematical control script and repair-area analysis are explanatory/post hoc
work, not new-method evidence. No novel theorem, performance benefit, significance,
equivalence or acceptance probability follows from passing these checks.

See[readiness](readiness.json),[supplementary replays](supplementary_replays.json),
[protocol](PROTOCOL.md). Resume with
`.venv-cuda/Scripts/python.exe -B -u -m scripts.compact_scratch_study --run`.
STOP:`results/compact_scratch_study/STOP`. No automatic study follows completion.
