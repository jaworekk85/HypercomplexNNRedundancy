# Component selection versus whole-unit pruning

Status: completed

## Measured results

| Setting | Seed | Method | Epoch30 accuracy (%) | CE |
|---|---:|---|---:|---:|
| cifar10 | 2026 | component_search | 90.70 | 0.317234 |
| cifar10 | 2026 | unit_energy | 90.50 | 0.318941 |
| cifar10 | 2026 | unit_search | 90.50 | 0.312782 |
| cifar10 | 2027 | component_search | 92.00 | 0.272018 |
| cifar10 | 2027 | unit_energy | 91.30 | 0.277138 |
| cifar10 | 2027 | unit_search | 91.20 | 0.275506 |
| cifar10 | 2028 | component_search | 91.30 | 0.293477 |
| cifar10 | 2028 | unit_energy | 91.70 | 0.286827 |
| cifar10 | 2028 | unit_search | 91.20 | 0.295530 |
| eurosat | 2026 | component_search | 94.00 | 0.153008 |
| eurosat | 2026 | unit_energy | 94.30 | 0.151324 |
| eurosat | 2026 | unit_search | 94.50 | 0.151164 |
| eurosat | 2027 | component_search | 95.20 | 0.140331 |
| eurosat | 2027 | unit_energy | 94.80 | 0.140043 |
| eurosat | 2027 | unit_search | 95.60 | 0.128311 |
| eurosat | 2028 | component_search | 95.30 | 0.127955 |
| eurosat | 2028 | unit_energy | 95.30 | 0.129067 |
| eurosat | 2028 | unit_search | 95.00 | 0.132817 |

## Interpretation limits

Primary final-epoch30component_search versus unit_search paired validation accuracy and CE, separate settings/source seeds and descriptive means. Report unit_energy baseline, all source-set overlaps, mixed quartets/roles, compact counts, initial quality and snapshots0/1/3/10/30. All18conditions receive new matched repair trajectories even if selected models coincide; coincident initializations are explicitly identified and are not independent parents. Record actual AMP attempted/successful/skipped updates. No best-epoch selection or post-outcome extension. A negative result remains negative. No significance, equivalence, semantic, novelty or conference-acceptance claim is assumed.
