import json

from matrix_mifune import validate_transition_state_summary


def test_validation_rejects_second_order_saddle(tmp_path):
    p = tmp_path / "summary.json"
    p.write_text(json.dumps({"converged": True, "final_frequencies_cm-1": [-300.0, -40.0, 20.0], "final_convergence": {}}))
    result = validate_transition_state_summary(p)
    assert result.status == "NOT_FIRST_ORDER_SADDLE"
    assert not result.first_order_saddle


def test_validation_requires_irc(tmp_path):
    p = tmp_path / "summary.json"
    p.write_text(json.dumps({"converged": True, "final_frequencies_cm-1": [-300.0, 20.0], "final_convergence": {"irc": False}}))
    result = validate_transition_state_summary(p)
    assert result.status == "IRC_NOT_VERIFIED"
    assert result.first_order_saddle
