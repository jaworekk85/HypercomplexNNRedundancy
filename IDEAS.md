# Ideas through 10 January 2027

Validation-only exploration on CIFAR-10 and EuroSAT. No CIFAR-10.1/SVHN access,
protocol freeze or confirmatory run before separate approval after the cutoff.
No new mechanism diagnostics unless explicitly requested. Log every new idea
here before computing, then update its outcome; keep failures and duplicates.

| ID | What it tests | Evidence / result | Place in six pages compared with B1 |
|---|---|---|---|
| I01 | Does a stronger zero-shot compensation predict better final repair? | Completed audited QNN and matched real controls show reversals; mild/frozen-BN real control is an exception. See results/real_valued_control/REPORT.md and results/go_no_go/REPORT_go_no_go.md. No new run. | Primary question; earns space ahead of B1. |
| I02 | Does fitting inside the Hamilton family beat fitting freely then projecting, with matched output objective and ridge? | Completed B1: positive in5/6dataset--compression means; CIFAR75%is negative. See results/structure_repair_diagnostics/REPORT.md. | Current secondary benchmark against which future ideas must justify replacing space. |

| I03 (2026-12-02) | Does A6 keep a zero-shot advantage over removal only while remaining non-inferior after30epochs (1ppmargin)? | Existing audited50%QNN validation means: A6-minus-removal after repair is-0.67ppCIFAR and+0.77ppEuroSAT. These point estimates do not establish non-inferiority. H3 is proposed in the DRAFT; no new run. | Earns an endpoint figure/practical question alongside B1; does not displace B1 or justify a confirmed method claim. |
| I04 (2026-12-02) | Mechanism hypothesis: large, ill-conditioned readout fitting amplifies sensitivity to batch-statistic BN. | Hypothesis only, informed by completed D3/A6/B3. No new diagnostic requested or run; existing interventions are partial. | One discussion sentence; insufficient evidence to replace B1. |
| I05 (2026-12-02) | Does the two-endpoint thesis differ from existing reconstruction/repair findings? Literature audit only; no data or compute budget. | POEM Section 4.5 already shows a before/after fine-tuning ranking reversal. Published GRAIL already describes sequential fitting. Candidate contribution narrows to controlled same-mask QNN evidence, below-removal repair outcomes and matched B1; priority unestablished. See LITERATURE.md. | Changes positioning of I01 rather than replacing B1. No new experiment, mechanism diagnosis or protocol change. |
| I06 (2026-12-02; completed Dec3) | Does the same-mask QNN reversal, including direct below removal after repair, extend to Q-ResNet-20? Does A6 hold at both endpoints? | Three-parent CIFAR validation, half internal width, 137,290 real trainables. Direct 72.17->85.10%; removal 12.40->86.30%; GRAIL 23.30->86.83%; A6 69.87->86.97%. Direct below removal in2/3parents, below GRAIL in3/3; one +0.30pp removal exception. Both audits passed: results/repair_replication/REPORT.md. No retuning or test access. | Earns an architecture paragraph/table in the paper while retaining B1. Propose a confirmatory arm; no automatic addition/freeze. |
| I07 (2026-12-02; completed Dec3) | Does omitting readout compensation also help real CNN6 repair without losing all its immediate recovery? | CIFAR/EuroSAT, three existing real parents each, 19,098 parameters, 0/30 epochs normal BN. A6 ends59.83/88.37%, versus direct57.43/84.63% and removal60.57/88.07%. Reused baselines; no new mechanism diagnostics. Both audits passed. | Audited real A6 points fill the endpoint figure. Mitigation, not a uniformly better pruning method or confirmed non-inferiority. |
| J01 (2026-12-02) | Replicate in GRAIL's native ResNet-18/CIFAR-10 setting. | Journal candidate only; explicitly out of IJCNN scope, not run or queued. | Deferred; no current six-page space. |
| J02 (2026-12-02) | Establish the causal mechanism of readout/normalization interactions. | Journal candidate only; no additional mechanism diagnostics authorized or queued. | Deferred; present article retains only the hypothesis and existing interventions. |
| J03 (2026-12-02) | Compare Q / real / PHM with equal budgets and fair training. | Journal candidate only; explicitly out of IJCNN scope, not run or queued. | Deferred; current real control is not an algebra-only comparison. |

For each new entry include date, hypothesis/failure condition, allowed data and
budget, outcome (including not run), source report, and whether its evidence
would displace B1 in the six-page article. The v-next drafting/literature check
adds no new empirical experiment or mechanism hypothesis.
