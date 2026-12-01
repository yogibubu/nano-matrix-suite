from matrix_qm import default_initial_hessian_level


def test_default_initial_hessian_levels_follow_method_hierarchy() -> None:
    assert default_initial_hessian_level("PBE0", "def2-TZVP").to_dict() == {
        "target_family": "hybrid_dft",
        "level": "L0",
        "method": "HF",
        "basis": "STO-3G",
    }
    assert default_initial_hessian_level("revDSD-PBEP86-D4", "def2-TZVP").to_dict() == {
        "target_family": "double_hybrid_or_mp2",
        "level": "L1",
        "method": "PBE0",
        "basis": "def2-SVP",
    }
    assert default_initial_hessian_level("MP2", "cc-pVTZ").level == "L1"
    assert default_initial_hessian_level("CCSD(T)", "cc-pVTZ").to_dict() == {
        "target_family": "coupled_cluster",
        "level": "L2",
        "method": "MP2",
        "basis": "cc-pVTZ",
    }


def test_default_initial_hessian_is_not_invented_for_unclassified_methods() -> None:
    assert default_initial_hessian_level("HF", "STO-3G") is None
    assert default_initial_hessian_level("", "") is None
