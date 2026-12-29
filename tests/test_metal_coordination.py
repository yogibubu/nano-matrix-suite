"""Independent shell counts, legacy invariance and accelerated channel parity."""
import json
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import (
    BulkCoordinationReference, CoordinationReference, calculate_metal_coordination,
)
from matrix_chem.native_topology import has_compiled_coordination_switch
from matrix_chem.topology.metal_coordination import (
    BULK_COORDINATION_REFERENCES, coordination_switch_jets,
)
from matrix_chem.topology.pipeline import build_topology_objects

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "verification/oracle_metal_coordination_20261230/organic_reference.json"


def _fcc(surface=False):
    a = 2.89*np.sqrt(2.0)
    basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    points = np.array([(np.array([i, j, k])+b)*a
                       for i in range(-2, 3) for j in range(-2, 3)
                       for k in range(-2, 3) for b in basis])
    if surface:
        points = points[points.sum(axis=1) <= 1e-8]
    return points, int(np.argmin(np.linalg.norm(points, axis=1)))


@pytest.mark.parametrize("surface,expected", [(False, 12), (True, 9)])
@pytest.mark.parametrize("backend", ["python", "compiled"])
def test_bulk_and_111_first_shell_counts(surface, expected, backend):
    if backend == "compiled" and not has_compiled_coordination_switch():
        pytest.skip("compiled coordination extension unavailable")
    x, center = _fcc(surface)
    result = calculate_metal_coordination(x, np.full(len(x), 47), backend=backend)
    assert result.metal_metal[center] == expected
    assert np.all(result.metal_ligand == 0)
    assert result.references[(47, 47)].outer_angstrom > 2*1.36+.75


@pytest.mark.parametrize("name", ["methane", "ethane", "benzene", "methanol"])
@pytest.mark.parametrize("backend", ["python", "compiled"])
def test_organic_graph_orders_and_all_saved_synthon_features_are_unchanged(name, backend, monkeypatch):
    if backend == "compiled" and not has_compiled_coordination_switch():
        pytest.skip("compiled coordination extension unavailable")
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", backend)
    saved = json.loads(REFERENCE.read_text())[name]
    cg, dg, _, synthons, _ = build_topology_objects(saved["coordinates"], saved["Z"])
    before = saved["code"]
    np.testing.assert_allclose(cg.coordination_numbers, before["cna"], rtol=0, atol=3e-15)
    np.testing.assert_allclose(cg._effective_radii, before["radii"], rtol=0, atol=3e-15)
    assert [list(pair) for pair in dg.bonds] == before["bonds"]
    np.testing.assert_allclose(cg.BO, before["bo"], rtol=0, atol=3e-15)
    assert np.all(cg.metal_coordination_numbers == 0)
    assert np.all(cg.metal_ligand_coordination_numbers == 0)
    assert synthons.metal_coordination is cg.metal_coordination
    for method, expected in before["features"].items():
        actual = [getattr(synthons, method)(i) for i in range(len(saved["Z"]))]
        if method == "canonical_signature_str":
            assert actual == expected
        else:
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14)


def test_organic_fast_path_never_screens_pairs(monkeypatch):
    import matrix_chem.topology.metal_coordination as owner
    monkeypatch.setattr(owner, "gpu_screen_candidate_pairs", lambda *a, **k: pytest.fail("organic screening"))
    assert owner.calculate_metal_coordination([[0, 0, 0]], [6]).screening_backend == "none"


def test_metal_ligand_reference_is_separate_and_exported():
    cg, _, _, synthons, _ = build_topology_objects([[0, 0, 0], [2.1, 0, 0]], [47, 7])
    legacy = cg.coordination_numbers.copy()
    np.testing.assert_array_equal(cg.metal_coordination_numbers, [0, 0])
    np.testing.assert_array_equal(cg.metal_ligand_coordination_numbers, [1, 1])
    assert synthons.cna_metal_ligand(0) == 1
    assert synthons.cna_metal(0) == 0
    np.testing.assert_array_equal(cg.coordination_numbers, legacy)
    assert synthons.cna(0) == legacy[0]
    record = json.loads(json.dumps(cg.metal_coordination.to_dict(), allow_nan=False))
    assert "fallback" in record["references"][0]["source"]
    assert record["distance_unit"] == "angstrom"
    with pytest.raises(ValueError):
        cg.metal_coordination.metal_ligand[0] = 4


def test_explicit_pair_reference_is_transported_through_pipeline():
    ref = CoordinationReference(2.4, 3., "explicit Ag-N contact reference")
    cg, _, _, synthons, _ = build_topology_objects(
        [[0, 0, 0], [2.2, 0, 0]], [47, 7], metal_pair_references={(7, 47): ref})
    assert synthons.cna_metal_ligand(0) == 1
    assert cg.metal_coordination.references[(7, 47)] == ref


def test_missing_bulk_and_unlike_metal_references_fail_explicitly():
    with pytest.raises(ValueError, match="explicit bulk/pair reference"):
        calculate_metal_coordination([[0, 0, 0], [2.5, 0, 0]], [26, 26])
    with pytest.raises(ValueError, match="explicit bulk/pair reference"):
        calculate_metal_coordination([[0, 0, 0], [2.89, 0, 0]], [47, 79])
    ref = CoordinationReference(3., 3.5, "specified Ag-Au pair; no silent mixing")
    result = calculate_metal_coordination([[0, 0, 0], [2.89, 0, 0]], [47, 79],
                                         pair_references={(79, 47): ref})
    np.testing.assert_array_equal(result.metal_metal, [1, 1])


def test_general_bulk_override_and_electronic_orders_keep_channels():
    ref = BulkCoordinationReference(2.5, 3.5, "specified phase", "sourced test fixture")
    cg, _, _, synthons, _ = build_topology_objects(
        [[0, 0, 0], [2.5, 0, 0]], [26, 26],
        metal_bulk_references={26: ref}, bond_order_overrides={(0, 1): .8})
    assert synthons.bond_order(0, 1) == .8
    np.testing.assert_array_equal(cg.metal_coordination_numbers, [1, 1])
    assert synthons.metal_coordination is cg.metal_coordination


def test_switch_derivatives_and_c2_support():
    ref = BULK_COORDINATION_REFERENCES[47].pair_reference()
    on, off = ref.inner_angstrom, ref.outer_angstrom
    points = np.linspace(on, off, 31)
    jets = coordination_switch_jets(points, on, off, backend="python")
    step = 1e-6
    finite_first = (coordination_switch_jets(points+step, on, off, backend="python")[:, 0]
                    - coordination_switch_jets(points-step, on, off, backend="python")[:, 0])/(2*step)
    finite_second = (coordination_switch_jets(points+step, on, off, backend="python")[:, 1]
                     - coordination_switch_jets(points-step, on, off, backend="python")[:, 1])/(2*step)
    np.testing.assert_allclose(jets[:, 1], finite_first, rtol=0, atol=1e-8)
    np.testing.assert_allclose(jets[1:-1, 2], finite_second[1:-1], rtol=0, atol=1e-7)
    np.testing.assert_array_equal(jets[0], [1, 0, 0])
    np.testing.assert_array_equal(jets[-1], [0, 0, 0])
    assert np.all((jets[:, 0] >= 0) & (jets[:, 0] <= 1))
    for distance in [off-1e-7, off, off+1e-7]:
        result = calculate_metal_coordination([[0, 0, 0], [distance, 0, 0]], [47, 47])
        assert max(result.metal_metal) < 1e-15


@pytest.mark.skipif(not has_compiled_coordination_switch(), reason="new native switch unavailable")
def test_native_and_python_jets_and_channels_match(monkeypatch):
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND_STRICT", "1")
    points = np.linspace(0, 6, 1003)
    a = coordination_switch_jets(points, 3.0345, 3.4885, backend="python")
    b = coordination_switch_jets(points, 3.0345, 3.4885, backend="compiled")
    np.testing.assert_allclose(a, b, rtol=2e-15, atol=2e-14)
    rng = np.random.default_rng(20261230)
    x = rng.uniform(-5, 5, (300, 3)); z = rng.choice([47, 6, 7, 8], len(x))
    a = calculate_metal_coordination(x, z, backend="python")
    b = calculate_metal_coordination(x, z, backend="compiled")
    np.testing.assert_allclose(a.metal_metal, b.metal_metal, rtol=2e-15, atol=2e-14)
    np.testing.assert_allclose(a.metal_ligand, b.metal_ligand, rtol=2e-15, atol=2e-14)


def test_translation_rotation_and_permutation_invariance():
    rng = np.random.default_rng(20261230)
    x = rng.uniform(-2, 2, (30, 3)); z = rng.choice([47, 6, 7, 8], len(x))
    a = calculate_metal_coordination(x, z)
    permutation = rng.permutation(len(x))
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    b = calculate_metal_coordination((x@rotation+12.)[permutation], z[permutation])
    np.testing.assert_allclose(a.metal_metal[permutation], b.metal_metal, rtol=0, atol=2e-13)
    np.testing.assert_allclose(a.metal_ligand[permutation], b.metal_ligand, rtol=0, atol=2e-13)


@pytest.mark.parametrize("args", [(0, 1, ""), (-1, 2, "test"), (2, 1, "test"), (1, np.nan, "test")])
def test_invalid_reference_is_rejected(args):
    with pytest.raises(ValueError):
        CoordinationReference(*args)


@pytest.mark.parametrize("coordinates,numbers", [([[0, 0, np.nan]], [47]), ([[0, 0, 0]], [47.]),
                                                   ([[0, 0, 0]], [119]), ([[0, 0]], [47])])
def test_invalid_input_is_rejected(coordinates, numbers):
    with pytest.raises(ValueError):
        calculate_metal_coordination(coordinates, numbers)


def test_real_mps_screening_parity(monkeypatch):
    import sys
    if sys.platform != "darwin":
        pytest.skip("MPS test requires native Mac hardware")
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    rng = np.random.default_rng(20261230)
    x = rng.uniform(-5, 5, (300, 3)); z = rng.choice([47, 6, 7, 8], len(x))
    monkeypatch.setenv("MATRIX_DEVICE", "cpu")
    a = calculate_metal_coordination(x, z, backend="python")
    monkeypatch.setenv("MATRIX_DEVICE", "mps")
    monkeypatch.setenv("MATRIX_TOPOLOGY_GPU_MIN_ATOMS", "1")
    monkeypatch.setenv("MATRIX_DEVICE_STRICT", "1")
    b = calculate_metal_coordination(x, z, backend="compiled")
    assert b.screening_backend.startswith("torch-mps")
    np.testing.assert_array_equal(a.pair_indices, b.pair_indices)
    np.testing.assert_allclose(a.metal_metal, b.metal_metal, rtol=0, atol=2e-14)
    np.testing.assert_allclose(a.metal_ligand, b.metal_ligand, rtol=0, atol=2e-14)


@pytest.mark.parametrize("name,expected", [
    ("Ag20_Td", [3]*4 + [6]*12 + [9]*4),
    ("Ag8_adsorbed", [3]*2 + [4] + [5]*4 + [6]),
])
def test_frozen_ag_clusters_recover_first_shell_degrees(name, expected):
    sample = json.loads((REFERENCE.parent / "cluster_geometries.json").read_text())[name]
    result = calculate_metal_coordination(sample["coordinates"], sample["Z"])
    np.testing.assert_array_equal(np.sort(result.metal_metal), expected)
    assert np.all(result.metal_ligand == 0)


def test_new_switch_preserves_existing_quintic_form():
    from matrix_zaff.gupta_angular import GuptaThreeBodyParameters, _switch
    parameters = GuptaThreeBodyParameters((0., 0., 0., 0.), 0.)
    r0 = 2.89
    r = np.linspace(0, 5, 503)
    existing = np.stack(_switch(r, r0, parameters), axis=-1)
    actual = coordination_switch_jets(r, r0*parameters.r_on_ratio, r0*parameters.r_off_ratio)
    # The existing ratio-based width and the new difference of endpoints
    # round differently; the largest second-derivative discrepancy is 1.5e-13.
    np.testing.assert_allclose(actual, existing, rtol=2e-14, atol=2e-13)


@pytest.mark.skipif(not has_compiled_coordination_switch(), reason="new native switch unavailable")
@pytest.mark.parametrize("values", [np.zeros((2, 2)), np.ones((3,)),
                                  np.array([[1., 2., 2.]]), np.array([[np.nan, 1., 2.]])])
def test_native_switch_rejects_malformed_input(values):
    from matrix_chem.native_topology import compiled_coordination_switch_jets
    with pytest.raises(ValueError):
        compiled_coordination_switch_jets(values)


def test_oracle_report_labels_both_channels_and_missing_bulk_data(tmp_path, monkeypatch):
    from matrix_chem.topology import topology_reporting
    monkeypatch.chdir(tmp_path)
    def no_symmetry(*args, **kwargs):
        raise RuntimeError("not part of this coordination check")
    monkeypatch.setattr(topology_reporting, "_symmetry_summary", no_symmetry)
    cg, dg, _, synthons, _ = build_topology_objects([[0, 0, 0], [2.89, 0, 0]], [47, 47])
    topology_reporting.print_topology_report(cg, dg, synthons)
    report = (tmp_path / "working/topology.report").read_text()
    assert "metal-metal=1.000000, metal-ligand=0.000000" in report
    assert "doi:10.1103/PhysRevB.48.22" in report
    cg, dg, _, synthons, _ = build_topology_objects([[0, 0, 0], [2.5, 0, 0]], [26, 26])
    topology_reporting.print_topology_report(cg, dg, synthons)
    assert "Metal coordination unavailable: explicit bulk/pair reference" in (
        tmp_path / "working/topology.report").read_text()


@pytest.mark.parametrize("evaluate_before", [False, True])
@pytest.mark.parametrize("numbers,distance", [([47, 47], 2.89), ([6, 6], 1.54)])
def test_channel_provider_preserves_pickle_and_shared_identity(numbers, distance, evaluate_before):
    import pickle
    cg, _, _, synthons, _ = build_topology_objects([[0, 0, 0], [distance, 0, 0]], numbers)
    if evaluate_before:
        synthons.cna_metal(0)
    restored_graph, restored_synthons = pickle.loads(pickle.dumps((cg, synthons)))
    np.testing.assert_array_equal(restored_graph.coordination_numbers, cg.coordination_numbers)
    assert restored_synthons.metal_coordination is restored_graph.metal_coordination
    np.testing.assert_array_equal(restored_graph.metal_coordination_numbers, cg.metal_coordination_numbers)


def test_normal_oracle_analysis_automatically_exports_metal_channels(tmp_path):
    from matrix_oracle import analyze_structure
    source = tmp_path / "Ag2.xyz"
    target = tmp_path / "Ag2.xyzin"
    source.write_text("2\nbulk-reference Ag pair\nAg 0 0 0\nAg 2.89 0 0\n")
    analyze_structure(source, target)
    text = target.read_text()
    assert "#METAL_COORDINATION" in text
    assert "STATUS AVAILABLE" in text
    assert "COLUMNS ATOM COVALENT_CNA METAL_METAL METAL_LIGAND" in text
    assert "doi:10.1103/PhysRevB.48.22" in text
    lines = text.splitlines()
    header = lines.index("COLUMNS ATOM COVALENT_CNA METAL_METAL METAL_LIGAND")
    for row in lines[header+1:header+3]:
        _, legacy, metal, ligand = row.split()
        assert float(legacy) == pytest.approx(.027219281719283506)
        assert float(metal) == 1
        assert float(ligand) == 0


def test_metal_channels_are_computed_without_explicit_access_or_options():
    cg, _, _, synthons, _ = build_topology_objects([[0, 0, 0], [2.1, 0, 0]], [47, 7])
    assert cg._metal_coordination is not None
    assert synthons._metal_coordination_provider.__self__ is cg


def test_enriched_organic_output_has_no_metal_section_and_removes_stale_data(tmp_path):
    from matrix_chem.geometry import MolecularGeometry
    from matrix_chem.link import write_topology_and_synthons_sections
    source = tmp_path / "CH.xyz"
    geometry = MolecularGeometry(("C", "H"), np.array([[0, 0, 0], [1.09, 0, 0]]))
    source.write_text("2\n\nC 0 0 0\nH 1.09 0 0\n#METAL_COORDINATION\nSTATUS OLD\n")
    write_topology_and_synthons_sections(source, geometry)
    assert "#METAL_COORDINATION" not in source.read_text()
