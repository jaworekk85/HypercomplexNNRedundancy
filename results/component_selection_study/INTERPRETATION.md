# Component selection versus whole-unit pruning: interpretation

Recorded2026-11-28. Sources:[protocol](PROTOCOL.md),[report](REPORT.md),
[summary](summary.json),[completion audit](completion_audit.json).

## Hypothesis

Selecting scalar components and regrouping them may improve actual compact
Hamilton networks over whole-unit selection at equal architecture and repair.
Intact groups remain legal. Improvement is not assumed.

## Measured results

Completed18/18models at05:56:24Europe/Warsaw:two settings, three source
seeds, three selection conditions,30repair epochs each,90saved snapshots.
The completion audit checked852frozen source/input hashes and180snapshot
artifacts. Updates:142794successful/142830attempted,36AMP skips. The stored
scheduler warning is retained; no recipe was altered after observing results.

| Setting | Whole-unit energy accuracy | Whole-unit search accuracy | Component search accuracy | Component minus unit search |
|---|---:|---:|---:|---:|
| CIFAR-10 |91.17%|90.97%|91.33%|+0.37pp|
| EuroSAT |94.80%|95.03%|94.83%|-0.20pp|

These are descriptive means over seeds2026/2027/2028 on the previously explored
1000-image validation split, at the prescribed final epoch30. Component-minus-
unit-search seed differences are+0.2/+0.8/+0.1ppCIFAR and-0.5/-0.4/+0.3ppEuroSAT.
Relative to the simple whole-unit energy baseline, mean gains are+0.17ppCIFAR
and+0.03ppEuroSAT. Mean validation CE(unit_energy/unit_search/component_search)
is0.294302/0.294606/0.294243CIFAR and0.140145/0.137431/0.140431EuroSAT.
Actual real trainables remain232266CIFAR and44794EuroSAT for every method.

All three CIFAR component-search models select intact, original-role quartets
at both sites; their second-site retained scalar sets differ from energy-only
selection by12components each. EuroSAT component search selects no mixed
quartets for2026, two at site0for2027, and one at each site for2028. Thus mixed
quartets occur at3/12selected component-search sites, in2/6full models. Original
component roles change at the two2028EuroSAT sites. No selected component model
has an identical initialization to another condition in its parent comparison.
Native assignments, full trajectories, CE, CHECK and all snapshots remain in
the summary and per-model files; no best epoch was selected. Test not evaluated.

## Interpretation

The required practical comparison has now been performed with changing retained
scalar sets and without the old partial-quartet completion reserve. It does not
establish a consistent compression advantage for component-level selection.
The small CIFAR accuracy advantage cannot be attributed to splitting quaternion
groups:all its selected groups remain intact. EuroSAT permits some mixed groups
but does not improve average accuracy or CE over matched whole-unit search.

The result supports reporting this bounded selection attempt as a mixed/negative
method result alongside the reconstruction and repair analysis. It does not
prove whole units are globally optimal, quaternion semantics are necessary,
component pruning cannot work, or the tested methods are practically equivalent.
The two searches cover different legal neighborhoods with bounded heuristic
proposals; this is not exhaustive optimization. Validation was already explored,
three source parents are limited, and no significance/novelty claim follows.
Do not pool these changing-set results with fixed-set repair as one intervention.

## Technical provenance

Pre-registration provenance: the first manual smoke test failed because the new
wrapper nested an existing checksum dictionary under another `sha256` key.
The wrapper was corrected before registration or scientific selection; the next
six-test run passed. Formal checks remain in
[development_checks.json](development_checks.json) and [readiness](readiness.json).

This study is complete. Current manuscript and evaluation decisions are in the
[research plan](../../docs/PLAN_IJCNN2027.md); no rerun is authorized here.
