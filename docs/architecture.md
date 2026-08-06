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
