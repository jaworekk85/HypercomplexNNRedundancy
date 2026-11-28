# Exact compact Hamilton scratch baselines

Status: completed

## Measured results

| Setting | Seed | Final epoch | Final val accuracy (%) | Final CE | Secondary selected epoch | Secondary val accuracy (%) | Successful/attempted |
|---|---:|---:|---:|---:|---:|---:|---:|
|cifar10|2026|200|91.20|0.394539|101|91.20|74970/75000|
|cifar10|2027|200|89.50|0.398315|102|90.70|74971/75000|
|cifar10|2028|200|91.40|0.368884|103|91.70|74971/75000|
|eurosat|2026|50|96.40|0.113578|47|96.40|7697/7700|
|eurosat|2027|50|96.00|0.124525|45|96.30|7697/7700|
|eurosat|2028|50|96.40|0.113272|48|97.10|7697/7700|

## Interpretation limits

Primary fixed final epoch200CIFAR/50EuroSAT accuracy and CE, all seeds and means, compared descriptively with existing30ep repaired conditions. Secondary minimum validation CE over epochs1..final is prespecified and explicitly labeled; initial epoch is not eligible. Save per-example validation/CHECK predictions and exact reload snapshots. Neither horizon nor checkpoint is chosen after outcomes. Same architecture does not imply equal total compute. Count parent training, selection/refitting and repair separately; report attempted/successful AMP updates and all skips. Previously explored validation is not blind evidence; no significance/equivalence/new-method claim.

Exactly six fresh models, same compact architecture and actual real parameter counts as the preceding grouping/selection studies. CIFAR input(0,R,G,B), EuroSAT(NIR,R,G,B), copied architecture conventions including scalar BN/split ReLU/dropout, but zero inherited values. SGD200ep and AdamW50ep recipes anchored to existing source models, not the weak low-LR30ep repair recipe. No hyperparameter search, extra seeds, ratios, algebras or test inference.
