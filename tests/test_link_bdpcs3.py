"""Regression against HBF1/weighted IS1 exports from BDPCS3_Join.

Reference: https://www.skies-village.it/webtools/bdpcs3_unified/
"""

import json
from pathlib import Path

import numpy as np
import pytest

from matrix_chem.geometry_io import read_xyz_atoms_coords
from matrix_cli.cli import main
from matrix_link.bdpcs3 import refine_bdpcs3_hbf1


FIXTURES = Path(__file__).parent / "fixtures" / "link_bdpcs3"


@pytest.mark.parametrize(
    "name,site_axis_parity",
    [
        ("chair", 1),
        ("outer_ts", -1),
        ("outer_twist", -1),
        ("inner_ts", -1),
        ("center_twist", -1),
    ],
)
def test_link_bdpcs3_matches_site(name, site_axis_parity, tmp_path, capsys):
    source = FIXTURES / f"{name}-dpcs3.xyz"
    target = tmp_path / "corrected.xyz"
    assert main(["link", "bdpcs3", str(source), "--out", str(target)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["iterations"] == 3
    assert report["covalent_bond_count"] == 16
    assert report["hydrogen_bond_count"] == 0
    assert report["max_distance_residual_angstrom"] < 2e-9

    atoms, actual, _ = read_xyz_atoms_coords(target)
    reference_atoms, reference, _ = read_xyz_atoms_coords(FIXTURES / f"{name}-bdpcs3-site.xyz")
    assert atoms == reference_atoms == read_xyz_atoms_coords(source)[0]
    # The website's pre-optimization axis basis has determinant -1 for
    # four inputs. Restore handedness before doing a proper rigid alignment.
    reference[:, 0] *= site_axis_parity
    reference -= reference.mean(axis=0)
    actual -= actual.mean(axis=0)
    left, _, right = np.linalg.svd(actual.T @ reference)
    left[:, -1] *= np.linalg.det(left @ right)
    displacement = actual @ left @ right - reference
    assert np.max(np.linalg.norm(displacement, axis=1)) < 1e-6


def test_hbf1_corrects_an_oxygen_donor_contact():
    atoms = ("O", "H", "H", "O", "H", "H")
    coordinates = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
            [2.85, 0.20, 0.0],
            [3.17, 1.05, 0.10],
            [3.45, -0.48, 0.30],
        ]
    )
    result = refine_bdpcs3_hbf1(atoms, coordinates)
    corrected = result.coordinates_angstrom
    assert result.covalent_bond_count == 4
    assert result.hydrogen_bond_count == 1
    assert np.linalg.norm(corrected[1] - corrected[3]) < np.linalg.norm(
        coordinates[1] - coordinates[3]
    )
    assert result.max_distance_residual_angstrom < 1e-7


@pytest.mark.parametrize("converged", [True, False])
def test_keymaker_only_corrects_converged_dpcs3(monkeypatch, tmp_path, capsys, converged):
    from types import SimpleNamespace
    from matrix_gui.keymaker_cli import run
    from matrix_link import input_deck
    from matrix_link.scan import _gaussian_route

    source = FIXTURES / "chair-dpcs3.xyz"
    atoms, coordinates, _ = read_xyz_atoms_coords(source)
    deck = tmp_path / "input.gjf"
    rows = "\n".join(f"{a} {x} {y} {z}" for a, (x, y, z) in zip(atoms, coordinates))
    deck.write_text(f"%Backend=gdv\n#p revDSDPBEP86D3/3F12- Opt\n\nChair\n\n0 1\n{rows}\n\n")
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.link.dpcs3_bdpcs3_request.v1",
                "input_deck": "input.gjf",
                "run_directory": "run",
            }
        )
    )

    def optimize(xyzin, *, backend, **kwargs):
        assert backend.basis_file.name == "3F12red.gbs"
        route = _gaussian_route(backend).casefold()
        assert route.count("revdsdpbep86d3") == 1
        assert "gen" in route and "pseudo=read" in route
        assert "3f12-" not in route
        return SimpleNamespace(
            status="converged" if converged else "max_steps",
            converged=converged,
            atoms=atoms,
            final_coordinates_angstrom=coordinates,
        )

    monkeypatch.setattr(input_deck, "optimize_geometry", optimize)
    monkeypatch.setattr(input_deck, "write_optimization_log", lambda *_: None)
    assert run(["--link-dpcs3-bdpcs3", str(request)]) == (0 if converged else 2)
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == ("completed" if converged else "skipped_unconverged")
    assert result["protocol_id"] == "link-dpcs3-bdpcs3.v1"
    assert (tmp_path / "run/link_bdpcs3.xyz").exists() is converged
    if converged:
        _, electronic, _ = read_xyz_atoms_coords(Path(result["dpcs3_xyz"]))
        _, corrected, _ = read_xyz_atoms_coords(Path(result["bdpcs3_xyz"]))
        np.testing.assert_array_equal(electronic, coordinates)
        assert np.linalg.norm(corrected - electronic) > 0.003


def test_reject_bdpcs3_after_incompatible_model():
    from matrix_link.bdpcs3 import prepare_dpcs3_backend
    from matrix_link.scan import QMScanBackend

    with pytest.raises(ValueError, match="requires the revDSD"):
        prepare_dpcs3_backend(QMScanBackend(name="gdv", method="PBE0", basis="3F12-"))
