"""The public warmup commands must expose failed measurement checks to callers."""

import contextlib
import io
import itertools
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ravel.actionability import cli
from ravel.actionability.core import kappa_update, target_loss
from ravel.actionability.measurement import joint_batch_update


class CliStatusTests(unittest.TestCase):
    def test_smoke_marks_a_failed_measurement_check(self):
        with patch.object(cli, "joint_expected_utility_mc", return_value=SimpleNamespace(J_q=1e6)):
            report = cli.smoke(20260730)
        self.assertFalse(report["exact_mc_agree_within_0_003"])
        self.assertEqual(report["status"], "fail")

    def test_failed_commands_return_nonzero_and_keep_the_report(self):
        cases = [("smoke", {"status": "fail"}), ("audit", {"passes": False})]
        for command, report in cases:
            with self.subTest(command=command), patch.object(cli, command, return_value=report):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    code = cli.main([command])
                self.assertEqual(code, 1)
                self.assertEqual(json.loads(output.getvalue()), report)

    def test_passing_commands_return_zero(self):
        cases = [("smoke", {"status": "pass"}), ("audit", {"passes": True})]
        for command, report in cases:
            with self.subTest(command=command), patch.object(cli, command, return_value=report):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main([command]), 0)


class MeanUpdateContractTests(unittest.TestCase):
    def test_shared_head_mean_update_obeys_draw_level_convexity(self):
        weight = np.array([0.2, -0.1])
        candidates = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
        evaluation = np.array([[0.3, 1.0], [1.0, -0.4], [-0.7, 0.2]])
        targets = np.array([1.0, 0.0, 1.0])
        for labels in itertools.product([0.0, 1.0], repeat=len(candidates)):
            with self.subTest(labels=labels):
                singleton_heads = [weight + kappa_update(weight, row, label)
                                   for row, label in zip(candidates, labels)]
                joint_head = joint_batch_update(weight, candidates, np.asarray(labels))
                np.testing.assert_allclose(joint_head, np.mean(singleton_heads, axis=0), rtol=0, atol=1e-14)
                singleton_loss = np.mean([target_loss(head, evaluation, targets) for head in singleton_heads])
                self.assertLessEqual(target_loss(joint_head, evaluation, targets), singleton_loss + 1e-12)


if __name__ == "__main__":
    unittest.main()
