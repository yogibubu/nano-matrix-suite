from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from matrix_smith.models import GICPrimitive
from matrix_smith.primitive_hessian import normalized_primitive_curvatures, build_primitive_sh, checked_inverse_action


def test_aliases_and_torsional_budget_are_not_counted_twice():
    p = GICPrimitive("p", "p", "TORSION", "D", (1, 2, 3, 4))
    q = replace(p, identifier="q", atoms=(5, 2, 3, 6))
    k, audit = normalized_primitive_curvatures((p, q), (0.18, 0.18))
    repeated, _ = normalized_primitive_curvatures((p, q, replace(p, identifier="r", atoms=p.atoms[::-1])), (0.18,)*3)
    assert sum(k) == pytest.approx(0.18)
    np.testing.assert_allclose((repeated[0]+repeated[2], repeated[1]), k)
    with pytest.raises(ValueError, match="conflicting"):
        normalized_primitive_curvatures((p, replace(p, identifier="r")), (0.18, 0.2))
    with pytest.raises(ValueError, match="positive"):
        normalized_primitive_curvatures((p,), (0.,))


@pytest.mark.parametrize("name", ["ethanol", "benzene", "cubane", "ferrocene", "water_dimer"])
def test_oracle_sh_sparse_and_dense_realizations(name, tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_fragments import write_fragment_build_section, write_interaction_center_section
    from matrix_oracle import write_oracle_sonic_contract_from_xyzin
    from matrix_smith import write_gic_definition_from_oracle_contract
    from matrix_link.optimizer import coordinate_model_from_xyzin, _initial_optimizer_hessian_selection, OptimizerSettings
    root = Path(__file__).resolve().parents[1]
    target = tmp_path / "m.xyzin"
    preprocess_to_enriched_xyz(root / f"packages/matrix-oracle/src/matrix_oracle/data/examples/{name}.xyz", target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_interaction_center_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    sh = build_primitive_sh(target)
    write_gic_definition_from_oracle_contract(target)
    from matrix_smith.definition import write_sycart_build_section
    write_sycart_build_section(target)
    from matrix_chem import read_enriched_xyz
    geometry = read_enriched_xyz(target)
    xyz = np.asarray(geometry.coordinates_angstrom)
    for kind in ("sycart", "sonic"):
        # SONIC minima now consume the xTB-derived SH; the old primitive
        # atlas remains the reference for the unchanged SYCART route.
        from matrix_smith.sonic_hessian import build_sonic_hessian
        sh = build_sonic_hessian(target) if kind == "sonic" else build_primitive_sh(target)
        model = coordinate_model_from_xyzin(target, kind=kind, task_regime="MINIMUM")
        j = model.directions_angstrom.T
        expected = sh.dense(j)
        action = sh.realize(lambda v: j@v, lambda v: j.T@v)
        vector = np.random.default_rng(9).normal(size=j.shape[1])
        np.testing.assert_allclose(action(vector), expected@vector, atol=1.e-9)
        np.testing.assert_allclose(expected, expected.T, atol=1.e-10)
        assert np.linalg.eigvalsh(expected)[0] > 0.
        actual, source = _initial_optimizer_hessian_selection(model, OptimizerSettings(),
            initial_hessian=None, atoms=geometry.atoms, coordinates_angstrom=xyz, xyzin_path=target)
        np.testing.assert_allclose(actual, expected, atol=1.e-7)
        assert ("xtb-anc-congruence" if kind == "sonic" else "oracle-primitives-normalized-congruence") in source
        inverse = checked_inverse_action(action, len(vector))
        np.testing.assert_allclose(action(inverse(vector)), vector, atol=1.e-6)
        # Exercise LINK's actual matrix-free chart and its unit conversion.
        from matrix_link.optimizer import GeometryEvaluationService, ANGSTROM_TO_BOHR
        sparse_model = coordinate_model_from_xyzin(target, kind=kind,
            task_regime="MINIMUM", matrix_free=True)
        service = GeometryEvaluationService(xyzin_path=target,
            run_dir=tmp_path / (kind + "-service"), coordinate_model=sparse_model,
            engine_command="true", settings=OptimizerSettings())
        active = (sparse_model.sycart_matrix_free_runtime.project(
            np.random.default_rng(7).normal(size=xyz.size)) if kind == "sycart"
            else np.random.default_rng(7).normal(size=len(sparse_model.labels)))
        tangent = service.cartesian_step_from_optimizer(active, xyz)
        covector = service.optimizer_covector_from_cartesian(
            sh.cartesian_action(tangent), xyz) / ANGSTROM_TO_BOHR
        np.testing.assert_allclose(active @ covector,
            tangent @ sh.cartesian_action(tangent), rtol=1.e-8)
        if kind == "sonic":
            from matrix_link.optimizer import _sonic_hessian_compliance_action
            inverse, inverse_audit = _sonic_hessian_compliance_action(sparse_model,
                xyzin_path=target, atoms=geometry.atoms, service=service)
            np.testing.assert_allclose(inverse(covector), active, atol=2.e-6)
            assert inverse_audit["gradient_evaluations"] == 0
        else:
            from matrix_link.optimizer import _matrix_free_sycart_davidson_preconditioner
            preconditioner, preconditioner_audit = _matrix_free_sycart_davidson_preconditioner(service, sparse_model)
            assert preconditioner is not None
            assert preconditioner_audit["curvature_source"] == "SH_ORACLE_PRIMITIVES_NORMALIZED"
        supplied = np.eye(len(model.labels)) * .7
        retained, _ = _initial_optimizer_hessian_selection(model, OptimizerSettings(),
            initial_hessian=supplied, atoms=geometry.atoms, coordinates_angstrom=xyz, xyzin_path=target)
        np.testing.assert_array_equal(retained, supplied)
    # Adding exact copies of every source leaves the Cartesian model unchanged.
    sh = build_primitive_sh(target)
    duplicated = tuple(sh.primitives) + tuple(replace(p, identifier=p.identifier+"COPY") for p in sh.primitives)
    raw = [1.]*len(sh.primitives)
    k, _ = normalized_primitive_curvatures(sh.primitives, raw)
    doubled, _ = normalized_primitive_curvatures(duplicated, raw+raw)
    np.testing.assert_allclose(doubled[:len(k)]+doubled[len(k):], k)


def test_inverse_rejects_singular_model():
    inverse = checked_inverse_action(lambda v: np.array([v[0], 0.]), 2, maximum_iterations=5)
    with pytest.raises(FloatingPointError, match="certification"):
        inverse(np.ones(2))


def test_redundancy_preserves_energy_and_chart_congruence():
    from scipy.sparse import csr_matrix
    from matrix_smith.primitive_hessian import PrimitiveSH
    p = GICPrimitive("p", "p", "TORSION", "D", (1, 2, 3, 4))
    q = replace(p, identifier="q", atoms=(5, 2, 3, 6))
    # Two measurements carrying the same central-bond rotation response.
    rows = np.array([[1., 0., 0.], [1., .2, 0.]])
    k, _ = normalized_primitive_curvatures((p, q), (.18, .18))
    original = PrimitiveSH((p, q), csr_matrix(rows), k, {})
    copied = (p, q, replace(p, identifier="copy"))
    weights, _ = normalized_primitive_curvatures(copied, (.18,)*3)
    duplicate = PrimitiveSH(copied, csr_matrix(np.vstack((rows, rows[0]))), weights, {})
    np.testing.assert_allclose(original.dense(np.eye(3)), duplicate.dense(np.eye(3)))
    assert original.cartesian_action(np.array([1., 0., 0.]))[0] == pytest.approx(.18)
    j = np.array([[1., .1], [0., 2.], [0., 0.]])
    change = np.array([[3., .4], [.2, .5]])
    np.testing.assert_allclose(original.dense(j @ change), change.T @ original.dense(j) @ change)
    assert original.dense(j)[0, 1] != 0.


def test_dihedral_full_reversal_preserves_value_derivative_and_symmetry_sign():
    from matrix_smith.evaluation import compiled_gic_primitive_csr
    from matrix_smith.symmetrization import _canonical_torsion_key_and_sign
    from scipy.sparse import csr_matrix
    p = GICPrimitive("p", "p", "TORSION", "D", (1, 2, 3, 4))
    reverse = replace(p, identifier="reverse", atoms=p.atoms[::-1])
    xyz = np.array([[0., 1., .2], [0., 0., 0.], [1., 0., 0.], [1.2, .4, 1.]])
    values, data, indices, indptr = compiled_gic_primitive_csr((p, reverse), xyz, reference_coords=xyz)
    rows = csr_matrix((data, indices, indptr), shape=(2, 12)).toarray()
    np.testing.assert_allclose(values[0], values[1], atol=1.e-12)
    np.testing.assert_allclose(rows[0], rows[1], atol=1.e-12)
    assert _canonical_torsion_key_and_sign(p.atoms) == _canonical_torsion_key_and_sign(reverse.atoms)


def test_invalid_typing_and_geometry_fail_closed(tmp_path):
    from matrix_smith.primitive_hessian import primitive_model_family
    p = GICPrimitive("p", "p", "TORSION", "D", (1, 2, 3, 4))
    assert primitive_model_family(p, {(1, 2), (2, 3), (3, 4)}) == "TORSION"
    assert primitive_model_family(p, {(2, 3)}) == "PSEUDO_BOND_TORSION"
    with pytest.raises(ValueError, match="elementary"):
        primitive_model_family(replace(p, function="IR"), set())
    with pytest.raises(ValueError, match="family budgets"):
        normalized_primitive_curvatures((p, replace(p, family="PSEUDO_BOND_TORSION")), (.1, .1))
    for value in (float("nan"), float("inf"), -1.):
        with pytest.raises(ValueError, match="positive"):
            normalized_primitive_curvatures((p,), (value,))
    from matrix_smith.contracts import GICForgeContractError
    with pytest.raises(GICForgeContractError):
        build_primitive_sh(tmp_path / "missing.xyzin")


@pytest.mark.parametrize("distortion", [0., .04])
def test_fullerene_primitive_sh_has_only_external_null_modes(tmp_path, distortion):
    from ase.build import molecule
    from ase.io import write
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_fragments import write_fragment_build_section
    from matrix_oracle import write_oracle_sonic_contract_from_xyzin
    source, target = tmp_path / "c60.xyz", tmp_path / "c60.xyzin"
    atoms = molecule("C60")
    atoms.positions += distortion * np.random.default_rng(2026).normal(size=(60, 3))
    write(source, atoms)
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    sh = build_primitive_sh(target)
    # Dense spectrum is a small-system test oracle, not a production operation.
    eigenvalues = np.linalg.eigvalsh(sh.dense(np.eye(180)))
    assert np.max(np.abs(eigenvalues[:6])) < 1.e-9
    assert eigenvalues[6] > 1.e-8
    assert "FULLERENE_FACE_DIAGONAL" in sh.audit["curvature_families"]
