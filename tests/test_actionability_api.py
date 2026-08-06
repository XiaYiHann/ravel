from __future__ import annotations

import numpy as np

from ravel.actionability.audit import audit_mc_result
from ravel.actionability.measurement import (
    cancellation_index,
    frozen_random_sets,
    global_candidate_uniforms,
    interaction_residual,
    joint_batch_update,
    joint_batch_update_scalar,
    joint_expected_utility_exact,
    joint_expected_utility_mc,
    matched_contrast,
    pointwise_vq_score,
    seal_panel,
    select_top_b,
)
from ravel.actionability.synthetic import make_synthetic_world, run_replay


def test_panel_is_disjoint_and_stable():
    first = seal_panel("public-test", 48, budget=6, n_calib=8, n_eval=16, world_seed=7)
    second = seal_panel("public-test", 48, budget=6, n_calib=8, n_eval=16, world_seed=7)
    assert first.panel_hash == second.panel_hash
    assert not (set(first.calib_ids) & set(first.candidate_ids) or set(first.calib_ids) & set(first.eval_ids) or set(first.candidate_ids) & set(first.eval_ids))


def test_joint_update_matches_scalar_and_b1():
    world = make_synthetic_world(8, budget=4)
    d = world.candidate_d[:4]
    labels = np.array([0.0, 1.0, 1.0, 0.0])
    assert np.allclose(joint_batch_update(world.base_weight, d, labels), joint_batch_update_scalar(world.base_weight, d, labels), atol=1e-12)


def test_exact_mc_and_independent_audit_agree():
    world = make_synthetic_world(9, budget=4)
    selected = select_top_b(pointwise_vq_score(world.candidate_q, world.candidate_u0, world.candidate_u1), 4)
    exact = joint_expected_utility_exact(world.base_weight, world.candidate_d[selected], world.candidate_q[selected], world.eval_d, world.eval_labels)
    uniforms = global_candidate_uniforms(len(world.candidate_q), 4096, world_seed=9)
    monte_carlo = joint_expected_utility_mc(world.base_weight, world.candidate_d[selected], world.candidate_q[selected], world.eval_d, world.eval_labels, uniforms=uniforms[:, selected])
    assert abs(exact.J_q - monte_carlo.J_q) < 0.003
    independent = audit_mc_result(monte_carlo, world.base_weight, world.candidate_d[selected], world.candidate_q[selected], world.eval_d, world.eval_labels, uniforms[:, selected])
    assert independent.passes


def test_paired_contrast_uses_draw_level_alignment():
    world = make_synthetic_world(10, budget=4)
    uniforms = global_candidate_uniforms(len(world.candidate_q), 64, world_seed=10)
    scores = pointwise_vq_score(world.candidate_q, world.candidate_u0, world.candidate_u1)
    pointwise_indices = select_top_b(scores, 4)
    pointwise = joint_expected_utility_mc(world.base_weight, world.candidate_d[pointwise_indices], world.candidate_q[pointwise_indices], world.eval_d, world.eval_labels, uniforms=uniforms[:, pointwise_indices])
    random_indices = frozen_random_sets(len(world.candidate_q), 4, seeds=(21000, 21001))
    random_results = [joint_expected_utility_mc(world.base_weight, world.candidate_d[item.selected_indices], world.candidate_q[item.selected_indices], world.eval_d, world.eval_labels, uniforms=uniforms[:, item.selected_indices]) for item in random_indices]
    contrast = matched_contrast(pointwise, random_results)
    expected_draw_differences = np.mean(np.stack([result.draw_losses for result in random_results]), axis=0) - pointwise.draw_losses
    assert contrast.n_draws == 64
    assert contrast.draw_differences.shape == (64,)
    assert np.allclose(contrast.draw_differences, expected_draw_differences)
    assert contrast.mean_difference == np.mean(expected_draw_differences)
    assert contrast.mc_se == np.std(expected_draw_differences, ddof=1) / np.sqrt(len(expected_draw_differences))


def test_synthetic_replay_preserves_declared_selector_condition():
    result = run_replay(11, budget=4, n_draws=64, random_set_count=3)
    assert result["selector_condition"] == "true_q_plus_oracle_U_from_heldout_E"


def test_chi_and_interaction_residual_remain_diagnostics():
    weight = np.array([0.2, -0.1])
    differences = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
    labels = np.array([1.0, 0.0, 1.0])
    chi = cancellation_index(weight, differences, labels)
    q = np.array([0.2, 0.7, 0.5])
    u0 = np.array([0.1, -0.2, 0.4])
    u1 = np.array([0.3, 0.8, -0.1])
    joint_utility = 0.9
    assert 0.0 <= chi <= 1.0
    assert interaction_residual(joint_utility, q, u0, u1) == joint_utility - np.mean(pointwise_vq_score(q, u0, u1))
