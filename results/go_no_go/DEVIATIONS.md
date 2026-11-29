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
