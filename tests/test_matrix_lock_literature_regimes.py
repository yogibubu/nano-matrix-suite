from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _module():
    path = ROOT / "tools/validation/validate_lock_literature_regimes.py"
    spec = importlib.util.spec_from_file_location("lock_literature_regimes", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_published_open_shell_regimes_pass():
    report = _module().build_report()
    assert report["status"] == "pass"
    assert report["cases"]["OH_18cm_transition_network"]["frequency_count"] == 4
    assert report["cases"]["OH_18cm_transition_network"]["data_rank"] == 3
    assert report["cases"]["CCN_Renner_Teller"]["maximum_two_state_error_MHz"] < 1e-8
    assert report["cases"]["CH3CO_spin_torsion_DVR"]["maximum_DVR_vs_Fourier_error_MHz"] < 2e-7
    assert report["cases"]["ClCN_two_quadrupole_nuclei"]["nuclear_order_maximum_energy_error_MHz"] < 2e-7
    g36 = report["cases"]["dimethyl_ether_two_equivalent_tops"]
    assert g36["group_order"] == 36
    assert g36["nuclear_spin_dimension"] == 64
    assert g36["nuclear_spin_irrep_multiplicities"] == {
        "A1A1": 10,
        "A1E": 3,
        "A2A2": 6,
        "A2E": 1,
        "EA1": 3,
        "EA2": 1,
        "EE": 8,
    }
    assert g36["maximum_basis_orthogonality_error"] < 1e-10
    assert g36["maximum_projector_idempotency_error"] < 1e-10
    assert g36["rovibrational_state_dimension"] == 75
    assert g36["maximum_rovibrational_basis_orthogonality_error"] < 1e-10
    assert "does not fit the dimethyl-ether catalog" in g36["qualification_limit"]
    dmtp = report["cases"]["dmtp_full_G36_rovibrational_action"]
    assert dmtp["assigned_line_count"] == 158
    assert dmtp["included_in_published_fit_count"] == 157
    assert dmtp["excluded_source_footnote_count"] == 1
    assert dmtp["distinct_rotational_assignments"] == 47
    assert dmtp["published_nuclear_spin_multiplicities"] == {
        "A1A1": 36,
        "A1E": 10,
        "A2A2": 28,
        "A2E": 6,
        "EA1": 10,
        "EA2": 6,
        "EE": 32,
    }
    assert dmtp["rovibrational_state_dimension"] == 75
