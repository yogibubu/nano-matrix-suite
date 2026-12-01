import json
import importlib
from pathlib import Path

import numpy as np


def test_fast_tda_ethylene_meci_converges_in_sycart(tmp_path: Path) -> None:
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_core import load_keymaker_protocol_library
    from matrix_link import SFTDAMECIProtocol, coordinate_model_from_xyzin
    from matrix_smith import write_gicforge_build_sections

    xyz = tmp_path / "ethylene.xyz"
    xyz.write_text(
        "6\n"
        "twisted pyramidalized ethylene MECI seed\n"
        "C -0.670000  0.040000  0.020000\n"
        "C  0.670000 -0.020000  0.050000\n"
        "H -1.230000  0.930000  0.080000\n"
        "H -1.230000 -0.930000 -0.020000\n"
        "H  1.230000  0.070000  0.930000\n"
        "H  1.230000 -0.030000 -0.930000\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "ethylene.xyzin"
    preprocess_to_enriched_xyz(xyz, xyzin, cartesian_symmetrization="retain")
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True, sycart=True)
    coordinate_model = coordinate_model_from_xyzin(
        xyzin,
        kind="sycart",
        task_regime="CONICAL_INTERSECTION",
    )
    protocol = SFTDAMECIProtocol(
        (1, 2),
        roots=6,
        maximum_iterations=40,
        gap_tolerance_hartree=2.0e-5,
        seam_gradient_tolerance=5.0e-4,
        minimum_principal_overlap=0.50,
        ambiguity_margin=0.005,
        maximum_step=0.08,
    )
    binding = load_keymaker_protocol_library().resolve_action(
        "exploitation",
        "link.optimize_sf_tda_meci",
        options={"backend": "matrix-gfn2"},
    )
    optimize_sf_tda_meci = getattr(
        importlib.import_module(binding.owner_api), binding.action
    )

    interrupted = optimize_sf_tda_meci(
        xyzin,
        run_dir=tmp_path / "meci",
        coordinate_model=coordinate_model,
        state_ids=(1, 2),
        charge=0,
        multiplicity=3,
        protocol=SFTDAMECIProtocol(
            (1, 2),
            roots=6,
            maximum_iterations=2,
            gap_tolerance_hartree=2.0e-5,
            seam_gradient_tolerance=5.0e-4,
            minimum_principal_overlap=0.50,
            ambiguity_margin=0.005,
            maximum_step=0.08,
        ),
    )
    assert not interrupted.converged

    result = optimize_sf_tda_meci(
        xyzin,
        run_dir=tmp_path / "meci",
        coordinate_model=coordinate_model,
        state_ids=(1, 2),
        charge=0,
        multiplicity=3,
        protocol=protocol,
        resume_state_tracking=True,
    )

    assert result.converged
    assert abs(result.gap_hartree) <= protocol.gap_tolerance_hartree
    assert result.iterations[-1].seam_gradient_inf_norm <= (
        protocol.seam_gradient_tolerance
    )
    assert result.iterations[-1].branching_rank == 2
    np.testing.assert_allclose(
        result.branching_plane.T @ result.branching_plane,
        np.eye(2),
        atol=2.0e-10,
    )
    checkpoint = json.loads(
        (tmp_path / "meci" / "sf_tda_tracking_checkpoint.json").read_text(
            encoding="utf-8"
        )
    )
    assert checkpoint["schema"] == "matrix.link.sf_tda_tracking_checkpoint.v1"
    assert checkpoint["atoms"] == ["C", "C", "H", "H", "H", "H"]
    assert len(checkpoint["fingerprints"]) == 2
    restart = json.loads(
        (tmp_path / "meci" / "sf_tda_meci_restart.json").read_text(
            encoding="utf-8"
        )
    )
    assert restart["schema"] == "matrix.link.sf_tda_meci_restart.v1"
    assert restart["accepted_iteration"] >= 2
    binding_record = json.loads(
        (tmp_path / "meci" / "keymaker_protocol.json").read_text(encoding="utf-8")
    )
    assert binding_record["protocol_id"] == "link-sf-tda-meci.v1"
    assert restart["keymaker_protocol_sha256"] == binding_record["sha256"]
