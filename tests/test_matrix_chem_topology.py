from __future__ import annotations

import itertools
import json
from io import StringIO
from pathlib import Path
import time

import networkx as nx
import numpy as np
import pytest
import matrix_chem

from matrix_chem import (
    AtomicSynthons,
    MATRIX_XYZ_TOPOLOGY_AUTOMORPHISMS_SCHEMA,
    MATRIX_XYZ_TOPOLOGY_SCHEMA,
    TOPOLOGY_SNAPSHOT_SCHEMA,
    build_topology_objects,
    bond_order_components,
    noncovalent_pauling_bond_order,
    pauling_bond_order,
    project_aromatic_ring_planarity,
    compare_topology_snapshot_entry,
    compare_qm_and_geometric_observables,
    preprocess_to_enriched_xyz,
    read_topology_automorphism_orbits,
    select_topology_automorphism_orbit,
    topology_snapshot_from_xyzin,
)
from matrix_chem.topology.topology_writer import write_topology_section
from matrix_chem.topology.discrete_graph import _graph_bridge_edges
from matrix_smith.topology_io import (
    _topology_bonds,
    _topology_rings,
    topology_bond_order_components_from_lines,
    topology_bond_orders_from_lines,
)


def test_matrix_chem_public_facade_is_complete_and_unique():
    assert len(matrix_chem.__all__) == len(set(matrix_chem.__all__))
    assert all(hasattr(matrix_chem, name) for name in matrix_chem.__all__)
    assert {
        "CollectiveVariableEvaluation",
        "evaluate_collective_variable",
        "evaluate_collective_variables",
        "build_noncovalent_job_manifest",
        "classify_primitive_coupling",
    } <= set(matrix_chem.__all__)


def test_graph_bridge_search_handles_very_large_linear_molecules_iteratively():
    atom_count = 5000
    bonds = tuple((atom, atom + 1) for atom in range(atom_count - 1))

    bridges = _graph_bridge_edges(atom_count, bonds)

    assert bridges == set(bonds)


def test_noncovalent_pauling_order_uses_only_resident_vdw_radius_scale():
    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.85, 0.0, 0.0)))
    reference = noncovalent_pauling_bond_order(0, 1, (1, 8), coordinates)
    displaced = noncovalent_pauling_bond_order(
        0,
        1,
        (1, 8),
        coordinates,
        distance=2.15,
    )

    assert 0.0 < displaced < reference < 1.0
    # The UFF radius sum is the only length in the exponent.
    assert displaced / reference == pytest.approx(
        np.exp(-0.30 / ((2.886 + 3.500) / 2.0))
    )

CORPUS = Path(__file__).resolve().parent / "fixtures" / "test_molecules" / "molecules"
GOLDEN_TOPOLOGY = (
    Path(__file__).resolve().parent / "fixtures" / "golden_corpus" / "matrix_topology_snapshots.json"
)


def test_topology_builds_graph_and_atomic_synthons_for_water():
    coords = [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
    ]
    atomic_numbers = [8, 1, 1]

    continuous, discrete, ringset, synthons, aromaticity = build_topology_objects(
        coords,
        atomic_numbers,
    )

    assert continuous.natoms == 3
    assert sorted(discrete.bonds) == [(0, 1), (0, 2)]
    assert ringset.rings == []
    assert isinstance(synthons, AtomicSynthons)
    assert synthons.Zeff(0) > 0.0
    assert synthons.canonical_signature(0)[0] == 8
    assert aromaticity.aromatic_atoms == set()


def test_zeff_signed_charge_response_preserves_element_bounds():
    """Positive charge lowers Zeff within the element-preserving range."""
    coords = np.asarray(((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)))
    values = []
    for charge in (0.8, -0.8):
        synthons = AtomicSynthons(
            Z=[8, 1, 1],
            coords=coords,
            neighbors=[[1, 2], [0], [0]],
        )
        synthons._external_charges = {0: charge, 1: -charge / 2.0, 2: -charge / 2.0}
        values.append(synthons)

    positive, negative = values
    assert positive.Zeff(0) < negative.Zeff(0)
    assert negative.Zeff(0) - positive.Zeff(0) > 0.0
    # The old L2 metric is retained only as an audit path and discarded charge
    # sign, so it gives the same result for the paired charges.
    assert positive.Zeff_legacy(0) == pytest.approx(negative.Zeff_legacy(0))
    # The signed metric uses the saturating radius interval [0, 2].
    assert positive.Zeff(0) >= positive.Z[0] - 0.5
    assert negative.Zeff(0) <= negative.Z[0] + 0.5 + 1e-12
    assert AtomicSynthons._saturating_ean(0.0) == pytest.approx(0.0)
    assert AtomicSynthons._saturating_ean(2.0) == pytest.approx(1.0)


def test_hydrogen_zeff_is_one_minus_charge():
    synthons = AtomicSynthons(
        Z=[1],
        coords=np.asarray(((0.0, 0.0, 0.0),)),
        neighbors=[[]],
    )
    synthons._external_charges = {0: 0.25}
    assert synthons.Zeff(0) == pytest.approx(0.75)
    synthons._external_charges = {0: -0.25}
    assert synthons.Zeff(0) == pytest.approx(1.25)


def test_zeff_pca_model_matches_lcb25_calibration_artifact():
    """Keep the production PCA constants synchronized with its provenance."""
    from matrix_chem.topology import descriptor_parameters as parameters

    artifact_path = (
        Path(matrix_chem.__file__).resolve().parent
        / "data"
        / "ean_pca_lcb25.json"
    )
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["schema"] == "matrix.chem.ean_pca_lcb25.v2"
    assert tuple(artifact["mean"]) == pytest.approx(parameters.EAN_PCA_MEAN)
    assert tuple(artifact["scale"]) == pytest.approx(parameters.EAN_PCA_SCALE)
    assert len(artifact["features"]) == 4
    assert artifact["features"] == [
        "cm5_charge_e",
        "compactness",
        "delocalization",
        "strain",
    ]
    assert tuple(artifact["pc1"]) == pytest.approx(parameters.EAN_PCA_PC1)
    # The constrained PCA keeps the physical charge response and reverses the
    # compactness loading, with a small explicit nonzero loading floor.
    assert artifact["pc1"][0] <= -0.049999
    assert artifact["pc1"][1] >= 0.05
    assert artifact["variance_loss_fraction"] == pytest.approx(
        parameters.EAN_PCA_VARIANCE_LOSS
    )
    assert artifact["eigenvalue"] == pytest.approx(parameters.EAN_PCA_EIGENVALUE)
    assert artifact["score_center"] == pytest.approx(parameters.EAN_PCA_SCORE_CENTER)
    assert artifact["score_scale"] == pytest.approx(parameters.EAN_PCA_SCORE_SCALE)
    assert artifact["amplitude"] == pytest.approx(parameters.EAN_PCA_AMPLITUDE)


def test_synthon_delocalization_is_incident_bond_order_product() -> None:
    """The revised D separates acetylene, cumulene, and aromatic centers."""

    acetylene = AtomicSynthons(
        Z=[6, 6, 1],
        coords=np.asarray(((0.0, 0.0, 0.0), (1.20, 0.0, 0.0), (-1.06, 0.0, 0.0))),
        neighbors=[[1, 2], [0], [0]],
    )
    acetylene._external_bond_orders = {(0, 1): 3.0, (0, 2): 1.0}
    cumulene = AtomicSynthons(
        Z=[6, 6, 6],
        coords=np.asarray(((-1.28, 0.0, 0.0), (0.0, 0.0, 0.0), (1.28, 0.0, 0.0))),
        neighbors=[[1], [0, 2], [1]],
    )
    cumulene._external_bond_orders = {(0, 1): 2.0, (1, 2): 2.0}
    aromatic = AtomicSynthons(
        Z=[6, 6, 6, 1],
        coords=np.asarray(
            ((0.0, 0.0, 0.0), (1.40, 0.0, 0.0), (-0.70, 1.212, 0.0), (0.0, -1.08, 0.0))
        ),
        neighbors=[[1, 2, 3], [0], [0], [0]],
    )
    aromatic._external_bond_orders = {
        (0, 1): 1.5,
        (0, 2): 1.5,
        (0, 3): 1.0,
    }

    assert acetylene.delocalization(0) == pytest.approx(3.0)
    assert cumulene.delocalization(1) == pytest.approx(4.0)
    assert aromatic.delocalization(0) == pytest.approx(2.25)
    assert len({acetylene.delocalization(0), cumulene.delocalization(1), aromatic.delocalization(0)}) == 3


def test_proposed_synthon_components_expose_sum_product_and_strain() -> None:
    synthons = AtomicSynthons(
        Z=[6, 6, 6, 1],
        coords=np.asarray(
            (
                (0.0, 0.0, 0.0),
                (1.34, 0.0, 0.0),
                (-1.34, 0.0, 0.0),
                (0.0, 0.0, 1.08),
            )
        ),
        neighbors=[[1, 2, 3], [0], [0], [0]],
    )
    synthons._external_charges = {0: -0.2, 1: 0.0, 2: 0.0, 3: 0.2}
    synthons._external_bond_orders = {
        (0, 1): 2.0,
        (0, 2): 1.0,
        (0, 3): 1.0,
    }

    charge, total, product, strain = synthons.synthon_components_v2(0)
    assert charge == pytest.approx(-0.2)
    assert total == pytest.approx(4.0)
    assert product == pytest.approx(2.0)
    assert strain == pytest.approx(synthons.strain(0))
    assert synthons.bond_order_sum(0, normalize=True) == pytest.approx(1.0)
    assert synthons.bond_order_product(0, normalize=True) == pytest.approx(0.5)

    synthons._external_strain = {0: 0.37}
    assert synthons.synthon_strain(0) == pytest.approx(0.37)


def test_geometric_synthon_uses_the_same_factors_for_mean_and_product() -> None:
    synthons = AtomicSynthons(
        Z=[6, 1, 1],
        coords=np.asarray(((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))),
        neighbors=[[1, 2], [0], [0]],
    )
    terms = synthons._compactness_terms(0)
    assert synthons.compactness(0) == pytest.approx(sum(terms) / len(terms))
    assert synthons.compactness_product(0) == pytest.approx(terms[0] * terms[1])
    assert synthons.synthon_components_geometric(0)[1:] == pytest.approx(
        (synthons.compactness(0), synthons.compactness_product(0), synthons.strain(0))
    )


def test_proposed_synthon_charge_and_bond_order_fallbacks_are_complete() -> None:
    synthons = AtomicSynthons(
        Z=[6, 8],
        coords=np.asarray(((0.0, 0.0, 0.0), (1.20, 0.0, 0.0))),
        neighbors=[[1], [0]],
    )
    # With no external observations, the charge uses the scaled
    # electronegativity difference and the bond order uses the Pauling path.
    assert np.isfinite(synthons.charge(0))
    assert np.isfinite(synthons.bond_order_sum(0))
    assert np.isfinite(synthons.bond_order_product(0))
    assert synthons.synthon_components_v2(0).shape == (4,)


def test_legacy_radial_dispersion_remains_available_under_explicit_name() -> None:
    synthons = AtomicSynthons(
        Z=[6, 6, 1],
        coords=np.asarray(((0.0, 0.0, 0.0), (1.20, 0.0, 0.0), (-1.00, 0.0, 0.0))),
        neighbors=[[1, 2], [0], [0]],
    )
    expected = (abs(1.20 - 1.10) + abs(1.00 - 1.10)) / (2.0 * 1.10)
    assert synthons.radial_dispersion(0) == pytest.approx(expected)


def test_topology_writer_uses_modern_xyzin_contract_for_smith_consumers():
    coords = [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
    ]
    atomic_numbers = [8, 1, 1]
    continuous, discrete, ringset, synthons, aromaticity = build_topology_objects(
        coords,
        atomic_numbers,
    )

    stream = StringIO()
    write_topology_section(
        stream,
        cg=continuous,
        dg=discrete,
        ringset=ringset,
        synthons=synthons,
        aromaticity=aromaticity,
    )

    lines = [line.rstrip("\n") for line in stream.getvalue().splitlines()]
    topology_start = lines.index("#TOPOLOGY") + 1
    topology = lines[topology_start:]
    assert topology[0] == f"SCHEMA {MATRIX_XYZ_TOPOLOGY_SCHEMA}"
    assert not any(line.startswith("ALIAS_SCHEMA ") for line in topology)
    assert "[BONDS]" in topology
    assert "[BOND_ORDERS]" in topology
    assert "[BOND_ORDER_COMPONENTS]" in topology
    assert "[RINGS]" in topology
    assert "[AUTOMORPHISMS]" in topology
    assert f"SCHEMA {MATRIX_XYZ_TOPOLOGY_AUTOMORPHISMS_SCHEMA}" in topology
    assert _topology_bonds(lines, natoms=3) == ((1, 2), (1, 3))
    assert topology_bond_orders_from_lines(lines, natoms=3).keys() == {(1, 2), (1, 3)}
    components = topology_bond_order_components_from_lines(lines, natoms=3)
    assert components.keys() == {(1, 2), (1, 3)}
    assert all(sum(values) > 0.0 for values in components.values())
    assert _topology_rings(lines, natoms=3) == ()


def test_oracle_exposes_label_preserving_ring_automorphisms(tmp_path):
    radius = 1.20
    pentagon = np.asarray(
        [
            (radius * np.cos(2.0 * np.pi * index / 5.0),
             radius * np.sin(2.0 * np.pi * index / 5.0),
             0.0)
            for index in range(5)
        ]
    )

    def write_and_read(numbers, name):
        continuous, discrete, ringset, synthons, aromaticity = build_topology_objects(
            pentagon,
            numbers,
        )
        target = tmp_path / name
        with target.open("w", encoding="utf-8") as stream:
            write_topology_section(
                stream,
                cg=continuous,
                dg=discrete,
                ringset=ringset,
                synthons=synthons,
                aromaticity=aromaticity,
            )
        return read_topology_automorphism_orbits(target)

    cyclopentane = write_and_read([6, 6, 6, 6, 6], "cyclopentane.xyzin")
    cyclopentane_ring = select_topology_automorphism_orbit(
        cyclopentane,
        kind="RING",
        index=1,
    )
    assert len(cyclopentane_ring.permutations) == 10

    oxolane = write_and_read([8, 6, 6, 6, 6], "oxolane.xyzin")
    oxolane_ring = select_topology_automorphism_orbit(oxolane, kind="RING", index=1)
    oxolane_system = select_topology_automorphism_orbit(
        oxolane,
        kind="RING_SYSTEM",
        index=1,
    )
    assert oxolane_ring.atoms == oxolane_system.atoms
    assert len(oxolane_ring.permutations) == 2
    assert oxolane_ring.permutations == oxolane_system.permutations


def test_ring_automorphism_must_extend_through_complete_substituents(tmp_path):
    radius = 1.20
    ring = np.asarray(
        [
            (radius * np.cos(2.0 * np.pi * index / 5.0),
             radius * np.sin(2.0 * np.pi * index / 5.0),
             0.0)
            for index in range(5)
        ]
    )

    def radial_chain(atom: int, length: int):
        direction = ring[atom] / np.linalg.norm(ring[atom])
        return [ring[atom] + 1.50 * step * direction for step in range(1, length + 1)]

    # The first external atom is carbon at both marked ring vertices.  Only a
    # full-graph extension distinguishes the ethyl and propyl substituents.
    coordinates = np.vstack((ring, radial_chain(0, 2), radial_chain(2, 3)))
    continuous, discrete, ringset, synthons, aromaticity = build_topology_objects(
        coordinates,
        [6] * len(coordinates),
    )
    target = tmp_path / "differently_substituted_cyclopentane.xyzin"
    with target.open("w", encoding="utf-8") as stream:
        write_topology_section(
            stream,
            cg=continuous,
            dg=discrete,
            ringset=ringset,
            synthons=synthons,
            aromaticity=aromaticity,
        )
    orbit = select_topology_automorphism_orbit(
        read_topology_automorphism_orbits(target),
        kind="RING",
        index=1,
    )
    assert orbit.permutations == ((0, 1, 2, 3, 4),)


def test_fullerene_automorphisms_are_complete_fast_and_cycle_basis_independent():
    golden_ratio = (1.0 + np.sqrt(5.0)) / 2.0
    icosahedron = []
    for first, second in itertools.product((-1.0, 1.0), repeat=2):
        icosahedron.extend(
            (
                (0.0, first, second * golden_ratio),
                (first, second * golden_ratio, 0.0),
                (first * golden_ratio, 0.0, second),
            )
        )
    vertices = np.unique(np.asarray(icosahedron, dtype=float), axis=0)
    distances = np.linalg.norm(vertices[:, None] - vertices[None, :], axis=2)
    edges = tuple(
        (left, right)
        for left in range(12)
        for right in range(left + 1, 12)
        if abs(float(distances[left, right]) - 2.0) < 1.0e-10
    )
    coordinates = np.asarray(
        [
            point
            for left, right in edges
            for point in (
                (2.0 * vertices[left] + vertices[right]) / 3.0,
                (2.0 * vertices[right] + vertices[left]) / 3.0,
            )
        ]
    ) * 2.1
    _continuous, discrete, ringset, synthons, aromaticity = build_topology_objects(
        coordinates,
        [6] * 60,
    )

    started = time.perf_counter()
    orbits = matrix_chem.build_topology_automorphism_orbits(
        discrete,
        ringset,
        synthons,
        [6] * 60,
        aromaticity=aromaticity,
    )
    elapsed = time.perf_counter() - started

    # C60 has 32 faces but cycle rank 31; choosing one minimum cycle basis
    # must not lower the full Ih graph-automorphism order from 120.
    assert len(ringset.rings) == 31
    assert len(orbits) == 32
    assert len(orbits[0].atoms) == 60
    assert len(orbits[0].permutations) == 120
    assert {len(orbit.permutations) for orbit in orbits[1:]} == {6, 10}
    assert elapsed < 5.0


@pytest.mark.parametrize(
    ("graph", "expected_order"),
    (
        (nx.cycle_graph(7), 14),
        (nx.cycle_graph(12), 24),
        (nx.complete_graph(4), 24),
        (nx.cubical_graph(), 48),
        (nx.octahedral_graph(), 48),
        (nx.dodecahedral_graph(), 120),
        (nx.icosahedral_graph(), 120),
    ),
    ids=("D7", "D12", "Td", "Oh-cube", "Oh-octahedron", "Ih-dodecahedron", "Ih-icosahedron"),
)
def test_high_order_graph_automorphism_families_are_complete_and_deterministic(
    graph,
    expected_order,
):
    adjacency = nx.to_numpy_array(graph, dtype=bool)

    first = matrix_chem.enumerate_labelled_graph_automorphisms(adjacency)
    second = matrix_chem.enumerate_labelled_graph_automorphisms(adjacency)

    assert first == second
    assert len(first) == expected_order
    assert len(set(first)) == expected_order
    for permutation in first:
        np.testing.assert_array_equal(
            adjacency,
            adjacency[np.ix_(permutation, permutation)],
        )


def test_bond_order_components_resolve_single_double_and_triple_indices():
    expected = {
        1.0: (1.0, 0.0, 0.0),
        2.0: (1.0, 1.0, 0.0),
        3.0: (1.0, 1.0, 1.0),
    }
    for total, values in expected.items():
        components = bond_order_components(total)
        assert (components.sigma, components.pi, components.pi_pi) == values
        assert components.total == total
        assert components.total_pi == values[1] + values[2]


def test_bond_order_component_ramps_are_nonnegative_c2_partitions():
    grid = np.linspace(0.0, 3.2, 3201)
    components = [bond_order_components(value) for value in grid]
    for total, item in zip(grid, components):
        assert min(item.sigma, item.pi, item.pi_pi) >= 0.0
        assert item.total == pytest.approx(total, abs=2.0e-15)
    for boundary in (1.0, 1.1, 2.0, 2.1):
        step = 1.0e-5
        left = bond_order_components(boundary - step)
        center = bond_order_components(boundary)
        right = bond_order_components(boundary + step)
        for name in ("sigma", "pi", "pi_pi"):
            left_slope = (getattr(center, name) - getattr(left, name)) / step
            right_slope = (getattr(right, name) - getattr(center, name)) / step
            assert left_slope == pytest.approx(right_slope, abs=2.0e-3)


def test_pauling_multiplicity_resolves_cc_multiple_bonds_and_dinitrogen():
    def multiplicity(atomic_number: int, distance: float):
        return pauling_bond_order(
            0,
            1,
            [atomic_number, atomic_number],
            np.array(((0.0, 0.0, 0.0), (distance, 0.0, 0.0))),
        )

    cc_single = multiplicity(6, 1.54)
    cc_double = multiplicity(6, 1.34)
    cc_triple = multiplicity(6, 1.20)
    n2_triple = multiplicity(7, 1.098)

    assert cc_single == pytest.approx(0.8751733, rel=1.0e-6)
    assert cc_single < cc_double < cc_triple
    assert bond_order_components(cc_single).total_pi == 0.0
    assert bond_order_components(cc_double).pi > 0.65
    assert bond_order_components(cc_double).pi_pi == 0.0
    assert bond_order_components(cc_triple).pi == pytest.approx(1.0)
    assert bond_order_components(cc_triple).pi_pi > 0.70
    assert bond_order_components(n2_triple).pi_pi > 0.85


def test_external_mayer_order_is_the_single_bond_order_and_drives_components():
    synthons = AtomicSynthons(
        Z=np.array([6, 6]),
        coords=np.array(((0.0, 0.0, 0.0), (1.40, 0.0, 0.0))),
        neighbors=[[1], [0]],
    )
    synthons._external_bond_orders = {(0, 1): 2.65}
    components = synthons.bond_order_components(0, 1)
    assert synthons.bond_order(0, 1) == 2.65
    assert components.sigma == pytest.approx(1.0)
    assert components.pi == pytest.approx(1.0)
    assert components.pi_pi == pytest.approx(0.65)


def test_complete_electronic_orders_can_recover_distorted_connectivity_explicitly():
    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.70, 0.0, 0.0)))
    plain = build_topology_objects(coordinates, [6, 1])[1]
    assert plain.bonds == []

    _continuous, electronic, _rings, synthons, _aromaticity = build_topology_objects(
        coordinates,
        [6, 1],
        external_charges={0: -0.1, 1: 0.1},
        bond_order_overrides={(0, 1): 0.82},
        charge_source="ORACLE MATRIX-GFN2 charges",
        bond_order_source="ORACLE MATRIX-GFN2 bond orders",
        electronic_connectivity=True,
    )

    assert electronic.bonds == [(0, 1)]
    assert synthons.bond_order(0, 1) == pytest.approx(0.82)
    assert synthons._bond_order_source == "ORACLE MATRIX-GFN2 bond orders"


def test_incomplete_qm_observables_fall_back_independently_without_partial_mixing():
    coords = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    _cg, _dg, _rings, synthons, _aromaticity = build_topology_objects(
        coords,
        [8, 1, 1],
        external_charges={0: -0.4, 1: 0.2},
        bond_order_overrides={(0, 1): 0.90},
        charge_source="QM CM5",
        bond_order_source="QM Mayer",
    )

    assert synthons._charge_source == "ORACLE electronegativity estimate"
    assert synthons._bond_order_source == "ORACLE Pauling estimate"
    assert synthons.charge(0) != pytest.approx(-0.4)
    assert synthons.bond_order(0, 1) == pytest.approx(
        pauling_bond_order(0, 1, [8, 1, 1], coords)
    )

    # The new synthon contract selects the two observables independently:
    # complete CM5 may coexist with Pauling, and complete Mayer may coexist
    # with electronegativity charges.  Partial arrays still fall back wholly.
    for charges, orders, charge_source, bond_source in (
        ({0: -0.4, 1: 0.2, 2: 0.2}, {(0, 1): 0.90}, "QM CM5", "ORACLE Pauling estimate"),
        ({0: -0.4, 1: 0.2}, {(0, 1): 0.90, (0, 2): 0.91}, "ORACLE electronegativity estimate", "QM Mayer"),
    ):
        _cg, _dg, _rings, paired, _aromaticity = build_topology_objects(
            coords,
            [8, 1, 1],
            external_charges=charges,
            bond_order_overrides=orders,
            charge_source="QM CM5",
            bond_order_source="QM Mayer",
        )
        assert paired._charge_source == charge_source
        assert paired._bond_order_source == bond_source


def test_qm_geometry_observable_comparison_reports_trend_not_a_second_model():
    coords = np.asarray(
        ((0.0, 0.0, 0.0), (1.21, 0.0, 0.0), (-0.62, 0.94, 0.0), (-0.62, -0.94, 0.0))
    )
    numbers = [6, 8, 1, 1]
    _cg, discrete, _rings, estimates, _aromaticity = build_topology_objects(coords, numbers)
    cm5 = {index: 1.4 * estimates.charge(index) + 0.02 for index in range(4)}
    mayer = {
        pair: 0.8 * estimates.bond_order(*pair) + 0.1 for pair in discrete.bonds
    }

    comparison = compare_qm_and_geometric_observables(
        coords,
        numbers,
        cm5_charges=cm5,
        mayer_bond_orders=mayer,
    )

    assert comparison.charge_pearson == pytest.approx(1.0)
    assert comparison.charge_spearman == pytest.approx(1.0)
    assert comparison.bond_order_pearson == pytest.approx(1.0)
    assert comparison.to_dict()["model"] == "ORACLE_UNIFIED"


def test_topology_golden_snapshots_are_stable(tmp_path):
    snapshot = json.loads(GOLDEN_TOPOLOGY.read_text(encoding="utf-8"))

    assert snapshot["schema"] == TOPOLOGY_SNAPSHOT_SCHEMA
    assert snapshot["rounding_decimals"] == 8
    assert snapshot["numeric_tolerance"] == pytest.approx(1.0e-3)
    assert len(snapshot["entries"]) >= 10

    for entry in snapshot["entries"]:
        xyzin = tmp_path / f"{entry['id']}.xyzin"
        # Golden topology snapshots describe the imported molecular graph,
        # before an optional quasi-symmetry projection changes bond lengths.
        preprocess_to_enriched_xyz(
            Path(entry["source"]),
            xyzin,
            cartesian_symmetrization="inspect",
        )
        comparison = compare_topology_snapshot_entry(
            entry,
            xyzin,
            rounding_decimals=snapshot["rounding_decimals"],
            numeric_tolerance=snapshot["numeric_tolerance"],
        )

        assert comparison.ok, "\n".join(comparison.messages)


def test_topology_uses_elementary_ring_basis_for_fused_cage_and_metallocene(tmp_path):
    expected = {
        "azulene.inp": 2,
        "pyrene.inp": 4,
        "cubane.inp": 5,
        "ferrocene.inp": 2,
        "ferrocene_staggered.inp": 2,
    }

    for molecule, ring_count in expected.items():
        xyzin = tmp_path / f"{Path(molecule).stem}.xyzin"
        preprocess_to_enriched_xyz(CORPUS / molecule, xyzin)
        snapshot = topology_snapshot_from_xyzin(xyzin)

        assert snapshot["ring_count"] == ring_count, molecule
        if molecule.startswith("ferrocene"):
            assert all(2 not in ring["atoms"] for ring in snapshot["rings"]), molecule


def test_aromaticity_is_conservative_for_fused_and_strained_ring_corpus(tmp_path):
    expected_aromatic_atoms = {
        "benzene.inp": 6,
        "pyrrole.inp": 5,
        "azulene.inp": 10,
        "acenaphtylene.inp": 10,
        "cyclopropenone.inp": 3,
        "pyrene.inp": 16,
        "ferrocene.inp": 10,
        "ferrocene_staggered.inp": 10,
        "cubane.inp": 0,
        "thujone.inp": 0,
    }

    for molecule, expected_count in expected_aromatic_atoms.items():
        xyzin = tmp_path / f"{Path(molecule).stem}.xyzin"
        preprocess_to_enriched_xyz(CORPUS / molecule, xyzin)
        snapshot = topology_snapshot_from_xyzin(xyzin)
        assert len(snapshot["aromatic_atoms"]) == expected_count, molecule


def test_aromaticity_recognizes_borazine_like_group13_pnictogen_ring():
    angles = np.arange(6, dtype=float) * np.pi / 3.0
    ring = np.column_stack(
        [1.43 * np.cos(angles), 1.43 * np.sin(angles), np.zeros(6)]
    )
    hydrogens = np.column_stack(
        [2.45 * np.cos(angles), 2.45 * np.sin(angles), np.zeros(6)]
    )
    coordinates = np.vstack([ring, hydrogens])
    numbers = np.asarray([5, 7, 5, 7, 5, 7, *([1] * 6)], dtype=int)

    _continuous, _discrete, rings, _synthons, aromaticity = build_topology_objects(
        coordinates, numbers
    )

    assert len(rings.rings) == 1
    assert aromaticity.aromatic_atoms == set(range(6))
    assert aromaticity.assignments[0].electron_count == 6
    assert aromaticity.assignments[0].criterion == "HUCKEL_4N_PLUS_2"


def test_persistent_aromatic_assignment_projects_local_ring_planarity():
    angles = np.arange(6, dtype=float) * np.pi / 3.0
    ring = np.column_stack(
        [1.39 * np.cos(angles), 1.39 * np.sin(angles), np.zeros(6)]
    )
    hydrogens = np.column_stack(
        [2.47 * np.cos(angles), 2.47 * np.sin(angles), np.zeros(6)]
    )
    coordinates = np.vstack([ring, hydrogens])
    coordinates[0, 2] = 0.04
    numbers = np.asarray([*([6] * 6), *([1] * 6)], dtype=int)
    _continuous, _discrete, rings, _synthons, aromaticity = build_topology_objects(
        coordinates, numbers
    )
    assert aromaticity.aromatic_atoms == set(range(6))

    projected = project_aromatic_ring_planarity(coordinates, aromaticity)
    centered = projected[:6] - projected[:6].mean(axis=0)
    _values, vectors = np.linalg.eigh(centered.T @ centered)
    plane_distances = np.abs(centered @ vectors[:, 0])

    assert float(np.max(plane_distances)) < 1.0e-9
    assert np.allclose(projected[6:], coordinates[6:])
