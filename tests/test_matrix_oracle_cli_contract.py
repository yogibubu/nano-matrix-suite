from matrix_oracle.cli import build_parser

def test_cli_contract_commands_are_stable():
    parser = build_parser()
    commands = set(parser._subparsers._group_actions[0].choices)
    assert {"analyze", "report", "batch", "doctor", "capabilities", "migrate-report"} <= commands


def test_analyze_requires_explicit_stationary_point_choice_for_ts_contract():
    parser = build_parser()
    minimum = parser.parse_args(["analyze", "water.xyz", "-o", "water.xyzin"])
    transition_state = parser.parse_args(
        [
            "analyze",
            "water.xyz",
            "-o",
            "water.xyzin",
            "--stationary-point",
            "transition-state",
        ]
    )

    assert minimum.stationary_point == "minimum"
    assert transition_state.stationary_point == "transition-state"
