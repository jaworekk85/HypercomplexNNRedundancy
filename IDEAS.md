# Ideas through 10 January 2027

Validation-only exploration on CIFAR-10 and EuroSAT. No CIFAR-10.1/SVHN access,
protocol freeze or confirmatory run before separate approval after the cutoff.
No new mechanism diagnostics unless explicitly requested. Log every new idea
here before computing, then update its outcome; keep failures and duplicates.

| ID | What it tests | Evidence / result | Place in six pages compared with B1 |
|---|---|---|---|
| I01 | Does a stronger zero-shot compensation predict better final repair? | Completed audited QNN and matched real controls show reversals; mild/frozen-BN real control is an exception. See results/real_valued_control/REPORT.md and results/go_no_go/REPORT_go_no_go.md. No new run. | Primary question; earns space ahead of B1. |
| I02 | Does fitting inside the Hamilton family beat fitting freely then projecting, with matched output objective and ridge? | Completed B1: positive in5/6dataset--compression means; CIFAR75%is negative. See results/structure_repair_diagnostics/REPORT.md. | Current secondary benchmark against which future ideas must justify replacing space. |

For each new entry include date, hypothesis/failure condition, allowed data and
budget, outcome (including not run), source report, and whether its evidence
would displace B1 in the six-page article. The v-next drafting/literature check
adds no new empirical experiment or mechanism hypothesis.
