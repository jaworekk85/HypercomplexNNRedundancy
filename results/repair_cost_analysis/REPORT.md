# Recovery cost from the saved 30-epoch trajectories

## Hypothesis / scope

Post hoc descriptive analysis: initial damage, integrated recovery gap and final quality are different quantities. No new inference or SGD. Fixed retained sets and changing-set selection remain separate interventions.

## Measured means over three source seeds

| Study | Setting | Comparator | Initial gap (pp) | Final gap (pp) | Signed mean gap, epochs0--30 (pp) | Mean CE gap over trajectory |
|---|---|---|---:|---:|---:|---:|
|changing_set|cifar10|component_search|0.200|-0.367|-0.177|-0.000738|
|changing_set|cifar10|unit_energy|0.567|-0.200|-0.083|0.001292|
|changing_set|eurosat|component_search|0.400|0.200|0.320|0.004833|
|changing_set|eurosat|unit_energy|7.633|0.233|0.262|0.008398|
|fixed_set|cifar10|free_100_0|9.900|0.333|0.858|0.010703|
|fixed_set|cifar10|role_100_0|8.200|0.333|0.687|0.011559|
|fixed_set|eurosat|free_100_0|29.333|2.133|3.951|0.124534|
|fixed_set|eurosat|role_100_0|21.300|2.367|3.118|0.097678|

Accuracy signs: reference minus comparator. CE signs: comparator minus reference. References are original grouping for fixed-set studies and unit_search for changing-set studies. Positive values favor the reference; negative values favor the comparator.

The integral is a trapezoidal approximation from saved epoch endpoints divided by30. It is measured in pp averaged over the prescribed epoch horizon, not epochs saved, FLOPs, a continuous-time observation or an equivalence threshold. The large initial gap contributes half one epoch interval; interpolation within that interval is not measured.

## Seed-level measurements

| Study | Setting | Comparator | Seed | Final gap (pp) | Signed mean accuracy gap (pp) | Signed mean CE gap | Successful/attempted |
|---|---|---|---:|---:|---:|---:|---:|
|fixed_set|cifar10|role_100_0|2026|0.100|0.477|-0.000268|11249/11250|
|fixed_set|cifar10|role_100_0|2027|0.300|0.775|0.026832|11248/11250|
|fixed_set|cifar10|role_100_0|2028|0.600|0.808|0.008113|11249/11250|
|fixed_set|cifar10|free_100_0|2026|0.300|0.500|0.009691|11249/11250|
|fixed_set|cifar10|free_100_0|2027|0.100|0.845|0.015179|11248/11250|
|fixed_set|cifar10|free_100_0|2028|0.600|1.230|0.007238|11248/11250|
|fixed_set|eurosat|role_100_0|2026|1.500|2.665|0.081094|4617/4620|
|fixed_set|eurosat|role_100_0|2027|3.000|3.148|0.097037|4616/4620|
|fixed_set|eurosat|role_100_0|2028|2.600|3.540|0.114901|4616/4620|
|fixed_set|eurosat|free_100_0|2026|2.100|4.185|0.135601|4617/4620|
|fixed_set|eurosat|free_100_0|2027|2.400|3.722|0.111626|4616/4620|
|fixed_set|eurosat|free_100_0|2028|1.900|3.947|0.126376|4617/4620|
|changing_set|cifar10|component_search|2026|-0.200|0.173|0.005867|11249/11250|
|changing_set|cifar10|component_search|2027|-0.800|-0.378|-0.004492|11249/11250|
|changing_set|cifar10|component_search|2028|-0.100|-0.327|-0.003590|11249/11250|
|changing_set|cifar10|unit_energy|2026|0.000|-0.042|0.005476|11249/11250|
|changing_set|cifar10|unit_energy|2027|-0.100|0.018|0.005496|11249/11250|
|changing_set|cifar10|unit_energy|2028|-0.500|-0.225|-0.007096|11249/11250|
|changing_set|eurosat|component_search|2026|0.500|0.358|0.002840|4617/4620|
|changing_set|eurosat|component_search|2027|0.400|0.517|0.012159|4617/4620|
|changing_set|eurosat|component_search|2028|-0.300|0.085|-0.000501|4617/4620|
|changing_set|eurosat|unit_energy|2026|0.200|0.060|0.002546|4617/4620|
|changing_set|eurosat|unit_energy|2027|0.800|0.757|0.015990|4617/4620|
|changing_set|eurosat|unit_energy|2028|-0.300|-0.030|0.006659|4617/4620|

## Interpretation and limits

Fixed-set mixing has both an initial penalty and a recovery cost over the chosen schedule. Long repair greatly narrows the accuracy gap; CIFAR final CE reverses the mean ranking, so accuracy alone does not establish uniformly better classification. The changing-set comparisons are much smaller and do not show a consistent benefit of component regrouping.

All seed values and signs are retained. No best epoch, p-value, practical equivalence, causally isolated dataset effect or general repair-time predictor is claimed. Three source parents and the previously explored validation split limit confirmation. One full-network mixed draw per policy is not a sampling distribution of all possible assignments. Per-image uncertainty and source-parent variation are different levels; this report does not estimate a confidence interval.

Recorded training-loop seconds omit some evaluations/checkpoint/refitting overhead and do not include parent training. They cannot justify an end-to-end speedup or a compute-matched comparison. Actual optimizer counts are in the CSV.

[Plot](recovery_gaps.png), [PDF](recovery_gaps.pdf), [all numerical values](seed_results.csv).
