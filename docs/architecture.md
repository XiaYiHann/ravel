# Architecture

The public package has one intentionally small runtime surface:

- `src/ravel/actionability/core.py` implements the normalized head update and
  target loss;
- `measurement.py` implements sealed panels, pointwise selection, joint
  updates, exact and Monte Carlo utility, matched contrasts and diagnostics;
- `synthetic.py` constructs the local Bradley--Terry fixture and replay;
- `audit.py` independently checks a Monte Carlo result; and
- `cli.py` exposes `smoke`, `replay` and `audit`.

The package is a measurement component, not an orchestration framework. It
does not define a shared API with the other repositories in the Post-Training
Evaluation Stack.

## Maintenance and measurement checks

Run `smoke` and `audit` before changing a selector or evaluator. A failed check
must remain visible in both the JSON report and the process exit status.
The next local checks use the existing synthetic fixtures; they do not acquire
labels, call a model, or establish real-data gains.

All singleton displacements use the same base head, and the joint update is their
mean. With the same target panel, convex loss, and label law, define the residual
as `R = J - mean(V)`. Thus `J = mean(V) + R`, and all A-minus-B contrasts obey
`delta J = delta mean(V) + delta R`. A sum or sequential update is a different
protocol. The draw-level convexity check in `tests/test_cli_status.py` guards this
normalization before broader replay; it is a finite fixture check, not an empirical
claim about acquisition superiority.
