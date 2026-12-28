import pytest


def test_terminal_sonic_handoff_is_attempted_above_force_gate():
    from matrix_link.optimizer import _terminal_sonic_handoff_policy

    policy = _terminal_sonic_handoff_policy(0.0552079, 0.0045)

    assert policy["terminal_force_gate_satisfied"] is False
    assert policy["terminal_force_gate_exceeded_by"] == pytest.approx(0.0507079)
    assert policy["terminal_route"].endswith("terminal_sonic_attempt")


def test_terminal_sonic_handoff_records_a_satisfied_force_gate():
    from matrix_link.optimizer import _terminal_sonic_handoff_policy

    policy = _terminal_sonic_handoff_policy(0.003, 0.0045)

    assert policy == {
        "terminal_force_gate_satisfied": True,
        "terminal_force_gate_exceeded_by": 0.0,
        "terminal_route": "sycart_then_sonic",
    }


def test_adaptive_force_limit_allows_early_sonic_handoff_for_regular_small_systems():
    from matrix_link.optimizer import _adaptive_sonic_force_limit

    assert _adaptive_sonic_force_limit(0.0045, 0.1043) == pytest.approx(0.078225)


def test_adaptive_force_limit_preserves_default_without_initial_force():
    from matrix_link.optimizer import _adaptive_sonic_force_limit

    assert _adaptive_sonic_force_limit(0.0045, None) == pytest.approx(0.0045)
