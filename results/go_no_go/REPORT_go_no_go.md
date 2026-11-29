# Completed go/no-go pilot: E0--E3

The registered serial queue completed on 29 November 2026 at 23:50 Europe/Warsaw.
All four completion audits passed. Counts are endpoint rows, including exact-condition reuse; they are not independent parent seeds.

| Phase | Rows | Registered gate |
|---|---:|---|
| E0 | 378 | GO |
| E1 | 360 | NOT-GO |
| E2 | 378 | NOT-GO |
| E3 | 72 | No gate |

Mechanical verdict: **PIVOT-WEAK**. Final scientific/publication choice belongs to the user.

## Measured results

E0: direct-minus-GRAIL+projection native mean gains at 50% removal/site are +37.67 pp CIFAR and +69.17 pp EuroSAT; 6/6 parent pairs are positive.
E1: S6 minus best baseline S4 gives +2.93 pp CIFAR and -1.03 pp EuroSAT; 4/6 pairs positive. E2/E3 therefore use S1.

### E2: complete 30-epoch means and full 50-epoch scratch

| Dataset | Removed/site | Direct30 | Projection30 | Removal30 | Scratch30 | Scratch50 |
|---|---:|---:|---:|---:|---:|---:|
| cifar | 25% | 70.43 | 72.37 | 71.63 | 68.03 | 71.77 |
| cifar | 50% | 55.80 | 61.43 | 61.17 | 60.50 | 63.23 |
| cifar | 75% | 26.70 | 37.10 | 41.10 | 41.67 | 45.60 |
| eurosat | 25% | 94.00 | 94.83 | 94.87 | 93.87 | 95.43 |
| eurosat | 50% | 85.50 | 90.27 | 89.13 | 91.23 | 92.93 |
| eurosat | 75% | 52.70 | 70.63 | 70.03 | 79.70 | 83.27 |

### E3: LR replay at 75% removal/site

| Dataset | Epochs | Recipe | Direct | Projection | Removal | Direct - projection | Direct - removal |
|---|---:|---|---:|---:|---:|---:|---:|
| cifar | 10 | FT-low | 16.53 | 28.87 | 33.90 | -12.33 | -17.37 |
| cifar | 10 | LR-rewind | 17.03 | 28.67 | 33.33 | -11.63 | -16.30 |
| cifar | 30 | FT-low | 26.70 | 37.10 | 41.10 | -10.40 | -14.40 |
| cifar | 30 | LR-rewind | 37.20 | 46.27 | 48.83 | -9.07 | -11.63 |
| eurosat | 10 | FT-low | 54.47 | 59.80 | 59.53 | -5.33 | -5.07 |
| eurosat | 10 | LR-rewind | 54.10 | 59.13 | 58.60 | -5.03 | -4.50 |
| eurosat | 30 | FT-low | 52.70 | 70.63 | 70.03 | -17.93 | -17.33 |
| eurosat | 30 | LR-rewind | 67.17 | 81.53 | 79.23 | -14.37 | -12.07 |

### Smallest tested budget with signed mean advantage below 0.5 pp

| Dataset | Removed/site | Contrast | First tested budget | Nonmonotone |
|---|---:|---|---:|---|
| cifar | 25% | C_direct - C_none | 10 | False |
| cifar | 25% | C_direct - GRAIL+proj | 3 | False |
| cifar | 50% | C_direct - C_none | 10 | True |
| cifar | 50% | C_direct - GRAIL+proj | 3 | True |
| cifar | 75% | C_direct - C_none | 3 | True |
| cifar | 75% | C_direct - GRAIL+proj | 3 | True |
| eurosat | 25% | C_direct - C_none | 10 | False |
| eurosat | 25% | C_direct - GRAIL+proj | 3 | False |
| eurosat | 50% | C_direct - C_none | 10 | False |
| eurosat | 50% | C_direct - GRAIL+proj | 10 | False |
| eurosat | 75% | C_direct - C_none | 10 | False |
| eurosat | 75% | C_direct - GRAIL+proj | 10 | False |

These are discrete, separately scheduled budgets, not continuous crossing-time estimates. Equality at 0.5 pp is not below the threshold.

## Interpretation

The direct-fit pipeline has a large zero-repair benefit in the tested settings. With the registered low-LR repair it is worse than GRAIL+projection after 30 epochs in all six dataset/removal means. LR rewinding improves 30-epoch accuracy at 75% removal but does not reverse the negative direct-minus-projection or direct-minus-removal mean signs at either tested budget or dataset.
This supports an immediate-preservation result, not a generally better repaired initialization. It does not identify a causal mechanism, establish quaternion superiority or show that all possible repair recipes fail. No acceptance probability or method-priority claim is inferred.

## Checks and resources

Official GRAIL class on actual real CNN6 FIT: maximum relative merged-weight error 1.74e-14 (<1e-6). Legacy residual-only real feature reconstruction is not identical to the positive-ridge all-channel GRAIL objective.
Allocated CUDA-session wall time: 11.752 hours, including CPU work while holding the device; this is not utilization-integrated GPU time. Historical six-parent epoch times: 2.171 hours, logged separately and excluding some setup/serialization. Native fits are shared across budgets; aliases have zero additional run cost.
The 1,188 endpoint rows refer to 972 distinct checkpoint directories, including 684 newly executed nonzero-budget training trajectories. Parent-seed replication remains three per dataset.
Local checkpoints/logits passed their phase audits. Completed CSV/ZIP pairs verify their exact metadata bytes. No new model forward pass or test access was performed during finalization. Earlier project test access remains disclosed.

## Files and remaining scope

Per-phase completed CSVs and metadata ZIPs retain all outcomes; restore with scripts/archive_go_no_go.py before reproducing frozen paths. FINAL_SUMMARY.json contains exact gates, curves and provenance. The four PDF figures in figures/ show E0/E1/E2/E3 comparisons.
Lower-priority label-axis, optional real direct-fit E0b and PHM Track B remain unrun; they are outside the completed queue. The current compensation manuscript reports E0 only and needs revision before it can describe the full completed pilot.

## Deviations and preparation failures

# Go/no-go deviations and preparation failures

## Interrupted overnight queue, 2026-11-29

- E0 stopped at05:58:14Europe/Warsaw, after99/378 completed rows, on
  WinError5 in atomic replacement of `state.json.tmp` with `state.json`.
  The waiting queue stopped at05:58:29; E1--E3 did not start. Original stderr
  and launch logs are retained. The failure was operational, not a scientific
  criterion failure. The GPU was idle until the user returned.
- Recovery adds separate operational modules that retry identical pilot-output
  file writes/replacements on transient Windows sharing failures for up to10s.
  Frozen numerical modules/configs and all GO conditions remain unchanged.
  New tests include a real Windows reader that temporarily blocks replacement,
  bounded persistent-error propagation and scope exclusion for other studies.
  Recovery registration verifies the original frozen definitions and completed
  model/logit/native hashes before restarting the serial E0/E1/E2/E3 queue.

## Approved before freeze

- S5 was clarified by the user on2026-11-29: teacher-hard-pseudo-label CE Taylor-FO,
  identity gates, grouped squared minibatch gradients; no KL baseline or0.9gates.
  This is incorporated into the protocol before registration, not a post-result change.

## Preparation record

- An E1 S5 synthetic derivative test initially rescaled every BN variance to.01,
  saturating the random fixture's softmax and correctly triggering the zero-score
  guard. The artificial rescaling was removed; the original random fixture has
  nonzero scores. This is not a failed check on an experimental parent or a
  change to S5, its numerical thresholds or the already frozen E0 code.

- The first synthetic exact-redundancy check used an unjustified zero-error
  tolerance under positive ridge and failed (MSE about7.05e-8 versus1e-8).
  The test now explicitly checks the positive-ridge residual and its reduction
  in the weak-ridge limit. The scientific ridge remains1e-3; this technical
  correction preceded registration and used no validation outcomes.

- GitHub's old GRAIL URL redirects to GRAIL_Compensation. The fixed official commit
  and MIT license were retrieved. Initial API handling assumed JSON where the connector
  returned decoded file text; corrected before any scientific use. A command-line
  transfer exceeded Windows' length limit; file transfer changed to patch transport.
  Retrieved blobs match the official Git blob hashes. No pilot quality result affected.
