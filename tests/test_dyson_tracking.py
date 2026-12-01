"""Phase tracking, rigid AO frames and approved input-template preservation."""

from dataclasses import replace
import numpy as np
import pytest

from matrix_apoc import DysonOrbital, ElectronicState, follow_dyson_orbital, reorient_dyson_orbital
from matrix_gaussian import write_gaussian_cartesian_template


def test_template_preserves_routes_and_overlays(tmp_path):
    source = tmp_path / "source.gjf"
    target = tmp_path / "point/job.gjf"
    before = "%mem=128GB\n%nprocshared=32\n%chk=water.chk\n#p RHF/jun-cc-pVTZ ExtraOverlays\n\n8/6=5,10=2/1,4;\n9/5=21/9;\n\nTitle\n\n0 1\n8 0 0 0\n1 0 1 0\n1 0 -1 0\n\n-15.0 -10.0\n\n"
    source.write_text(before)
    write_gaussian_cartesian_template(source, target, [[0, 0, 0.1], [0, 1.01, 0], [0, -1.01, 0]])
    after = target.read_text()
    assert before.split("0 1\n")[0] == after.split("0 1\n")[0]
    assert after.endswith("\n\n-15.0 -10.0\n\n")
    assert source.read_text() == before
    with pytest.raises(ValueError):
        write_gaussian_cartesian_template(source, source, np.zeros((3, 3)))
    source.write_text(before + "--Link1--\n")
    with pytest.raises(ValueError):
        write_gaussian_cartesian_template(source, target, np.zeros((3, 3)))


def test_follow_retains_actual_pole_norm():
    state = ElectronicState(
        np.array([2]), np.zeros((1, 3)), np.eye(2), (np.eye(2),), (np.array([2.0, 0.0]),)
    )
    reference = DysonOrbital(state, np.array([np.sqrt(0.6), 0]), 0.6, 12.0, "1", "NR2", "test")
    candidate = replace(reference, coefficients_ao=np.array([-np.sqrt(0.8), 0]), pole_strength=0.8)
    chosen, match = follow_dyson_orbital(reference, [candidate], cross_overlaps=[np.eye(2)])
    assert match.phase == -1 and match.normalized_overlap == pytest.approx(1.0)
    assert chosen.norm_squared == pytest.approx(0.8)
    assert candidate.coefficients_ao[0] < 0
    with pytest.raises(ValueError, match="continuity"):
        follow_dyson_orbital(
            reference, [candidate, candidate], cross_overlaps=[np.eye(2), np.eye(2)]
        )


def test_rigid_frame_rotates_ao_shapes():
    from pyscf import gto
    from scipy.spatial.transform import Rotation
    from matrix_apoc import gaussian_basis_from_pyscf
    from matrix_sparks.continuum import AODysonOrbital

    mol = gto.M(atom="O 0 0 .2; H 0 1.4 -.8; H 0 -1.4 -.8", unit="Bohr", basis="sto-3g", verbose=0)
    overlap = mol.intor_symmetric("int1e_ovlp")
    values, vectors = np.linalg.eigh(overlap)
    coefficients = (vectors / np.sqrt(values)) @ vectors.T
    occupations = np.array([2.0] * 5 + [0.0] * 2)
    density = (coefficients * occupations) @ coefficients.T
    state = ElectronicState(
        mol.atom_charges(),
        mol.atom_coords(),
        overlap,
        (coefficients,),
        (occupations,),
        density_matrices_ao=(density,),
        basis=gaussian_basis_from_pyscf(mol),
    )
    vector = np.array([0.2, 0.3, 0.4, 0.5, 0.2, -0.1, -0.3])
    vector *= np.sqrt(0.9 / np.sum(vector**2))
    dyson = DysonOrbital.from_mo(
        state,
        vector,
        pole_strength=0.9,
        ionization_energy_ev=12.0,
        channel="1",
        method="test",
        source="fixture",
    )
    rotation = Rotation.from_rotvec([0.2, 0.3, 0.4]).as_matrix()
    shift = np.array([0.3, -0.2, 0.4])
    target = state.coordinates_bohr @ rotation + shift
    moved, alignment = reorient_dyson_orbital(dyson, target)
    points = np.array([[0.3, 0.7, 1.2], [-0.4, -0.2, 0.8], [1.0, 0.3, 0.2]])
    np.testing.assert_allclose(
        AODysonOrbital.from_apoc(moved)(points @ rotation + shift),
        AODysonOrbital.from_apoc(dyson)(points),
        atol=1e-12,
    )
    assert alignment.maximum_geometry_error_bohr < 1e-12
    returned, _ = reorient_dyson_orbital(moved, state.coordinates_bohr)
    chosen, match = follow_dyson_orbital(dyson, [returned])
    assert match.normalized_overlap == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(chosen.coefficients_ao, dyson.coefficients_ao, atol=1e-12)
    bad = target.copy()
    bad[0, 2] += 0.01
    with pytest.raises(ValueError, match="distort"):
        reorient_dyson_orbital(dyson, bad)
