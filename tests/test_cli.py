from __future__ import annotations

import json

import pytest

from ravel.actionability.cli import main


@pytest.mark.parametrize("command", ["smoke", "replay", "audit"])
def test_public_commands_emit_json(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([command, "--seed", "20260730"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert isinstance(payload, dict)


def test_smoke_reports_declared_synthetic_boundary(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["smoke", "--seed", "20260730"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "pass"
    assert payload["selector_condition"] == "true_q_plus_oracle_U_from_heldout_E"
