"""Command-line smoke, synthetic replay, and independent-audit entry points."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from typing import Any

import numpy as np

from .audit import audit_mc_result
from .measurement import global_candidate_uniforms, joint_batch_update, joint_expected_utility_exact, joint_expected_utility_mc, pointwise_vq_score, select_top_b
from .synthetic import make_synthetic_world, run_replay


def _jsonable(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def smoke(seed: int) -> dict[str, object]:
    """Run compact invariants without accessing external data or model weights."""
    world = make_synthetic_world(seed, budget=4)
    scores = pointwise_vq_score(world.candidate_q, world.candidate_u0, world.candidate_u1)
    selected = select_top_b(scores, 4)
    single = joint_batch_update(world.base_weight, world.candidate_d[selected[:1]], np.array([1.0]))
    exact = joint_expected_utility_exact(world.base_weight, world.candidate_d[selected[:4]], world.candidate_q[selected[:4]], world.eval_d, world.eval_labels)
    uniforms = global_candidate_uniforms(len(world.candidate_q), 4096, world_seed=seed)
    monte_carlo = joint_expected_utility_mc(world.base_weight, world.candidate_d[selected[:4]], world.candidate_q[selected[:4]], world.eval_d, world.eval_labels, uniforms=uniforms[:, selected[:4]])
    c, a, e = set(world.panel.calib_ids), set(world.panel.candidate_ids), set(world.panel.eval_ids)
    checks = {
        "panel_disjoint": not bool(c & a or c & e or a & e),
        "b1_shape_matches": single.shape == world.base_weight.shape,
        "exact_mc_agree_within_0_003": abs(exact.J_q - monte_carlo.J_q) < 0.003,
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        **checks,
        "exact_mc_gap": abs(exact.J_q - monte_carlo.J_q),
        "selector_condition": "true_q_plus_oracle_U_from_heldout_E",
    }


def audit(seed: int) -> dict[str, object]:
    """Run the independent scalar audit against one public MC evaluation."""
    world = make_synthetic_world(seed, budget=4)
    selected = select_top_b(pointwise_vq_score(world.candidate_q, world.candidate_u0, world.candidate_u1), 4)
    uniforms = global_candidate_uniforms(len(world.candidate_q), 128, world_seed=seed)
    result = joint_expected_utility_mc(world.base_weight, world.candidate_d[selected], world.candidate_q[selected], world.eval_d, world.eval_labels, uniforms=uniforms[:, selected])
    return asdict(audit_mc_result(result, world.base_weight, world.candidate_d[selected], world.candidate_q[selected], world.eval_d, world.eval_labels, uniforms[:, selected]))


def replay_summary(seed: int) -> dict[str, object]:
    """Return a compact CLI report while keeping per-draw values available to the API."""
    report = run_replay(seed)
    contrast = report.pop("paired_contrast")
    assert hasattr(contrast, "mean_difference")
    report["paired_contrast"] = {
        "mean_difference": contrast.mean_difference,
        "mc_se": contrast.mc_se,
        "n_draws": contrast.n_draws,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAVEL Actionability public measurement commands")
    parser.add_argument("command", choices=("smoke", "replay", "audit"))
    parser.add_argument("--seed", type=int, default=20260730)
    args = parser.parse_args(argv)
    output = smoke(args.seed) if args.command == "smoke" else replay_summary(args.seed) if args.command == "replay" else audit(args.seed)
    print(json.dumps(_jsonable(output), indent=2, sort_keys=True))
    if args.command == "smoke":
        return 0 if output["status"] == "pass" else 1
    if args.command == "audit":
        return 0 if output["passes"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
