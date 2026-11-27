# RAVEL

RAVEL is an auditable measurement toolkit for asking whether a pointwise
preference-acquisition ranking remains actionable after the selected labels are
applied together in one joint batch update.

**Pipeline layer:** preference data. RAVEL is one independent component of the
[Post-Training Evaluation Stack](https://github.com/XiaYiHann/posttrain-eval-stack).

## Install

```bash
python -m pip install -e .
```

## Quickstart

The commands below generate a small logistic Bradley--Terry world locally.
They do not contact a provider or download a model or dataset.

```bash
python -m ravel.actionability smoke --seed 20260730
python -m ravel.actionability replay --seed 20260730
python -m ravel.actionability audit --seed 20260730
```

`smoke` and `audit` return exit code 1 when a reported check fails, while keeping
the JSON diagnostics on stdout. Exit code 0 confirms only their declared checks;
`replay` reports a synthetic measurement and does not certify a scientific claim.

The public contract uses sealed, pairwise-disjoint calibration, candidate and
evaluation panels; a declared `true-q + oracle-U` synthetic selector; one mean
joint update; held-out target-loss utility; exact or common-random-number Monte
Carlo evaluation; and matched random comparators.

## Public boundary / What this toolkit does NOT establish

This clean export contains only the synthetic `ravel.actionability` surface.
It contains no raw preference dataset, model weight, private feature cache,
paper, review record or historical experiment output.

Passing the tests or commands establishes the implemented synthetic
measurement semantics. It does not establish deployable preference
probabilities, real-data identification, universal acquisition superiority, or
iterative DPO/RLHF improvement. Cancellation and interaction quantities remain
diagnostics rather than replacement outcomes.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

The package uses a `src/` layout. See [the architecture note](docs/architecture.md)
and [data boundary](docs/data-boundary.md) for the public surface.

For an existing NumPy environment without pytest, the focused CLI-status and
mean-update checks can also run with the standard library:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_cli_status.py
```

## License

MIT. See [LICENSE](LICENSE).
