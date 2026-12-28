from dataclasses import replace
import json

import numpy as np
import pytest

from matrix_oracle.force_field_topology import OracleForceFieldTopology, freeze_force_field_topology
from matrix_smith.force_field_chart import bind_force_field_chart
from matrix_architect.force_field_pipeline import (
    SonicFamilyRegistry, SonicTermSpecification, build_gfnff_runtime,
    build_zaff_sonic_objective, force_field_route, prepare_gfnff_model,
)
from matrix_zaff.sonic_bonded import ScalarSonicKernel
from matrix_zaff.radial import MorsePotential

from tests.test_matrix_zaff_sonic_geometry import _case
try:
    from tests.test_matrix_gfnff_libxtb_parity import _complete_water_model, XYZ_BOHR
except ModuleNotFoundError:  # Experimental GFN2/GFN-FF fixtures are not shipped here.
    _complete_water_model = None
    XYZ_BOHR = None


def _topology():
    return OracleForceFieldTopology(
        ("O", "H", "H"), (-.4, .2, .2), (7.6, .6, .6),
        ((0, 1, .87), (0, 2, .93)), json.dumps([{"type": "O"}, {"type": "H"}, {"type": "H"}]), True)


def test_snapshot_roundtrip_continuous_orders_and_epoch_identity():
    topology = _topology()
    assert OracleForceFieldTopology.from_dict(topology.to_dict()) == topology
    assert topology.bond_orders[0][2] == .87
    assert replace(topology, epoch=1).fingerprint != topology.fingerprint
    payload = topology.to_dict()
    payload["synthons"][0]["type"] = "changed"
    assert json.loads(topology.synthon_records_json)[0]["type"] == "O"
    with pytest.raises(ValueError, match="duplicated"):
        replace(topology, bond_orders=((0, 1, 1.), (1, 0, 1.)))
    with pytest.raises(ValueError, match="complete finite"):
        replace(topology, charges=(np.nan, 0., 0.))


def test_freeze_existing_perception_does_not_reperceive_or_round():
    class Synthons:
        Z = (1, 1)

        def canonical_signature_str(self, i):
            return f"synthon-{i}"

        def bond_order(self, a, b):
            return .8765

        def __getattr__(self, name):
            return lambda i: 1.2 if name == "Zeff" else .25

    topology = freeze_force_field_topology(("H", "H"), ((0, 1),), Synthons(), reliable=True)
    assert topology.bond_orders == ((0, 1, .8765),)
    assert topology.effective_atomic_numbers == (1.2, 1.2)
    assert topology.charges == (.25, .25)


def test_internal_routes_and_uncertain_topology_fail_closed():
    topology = _topology()
    assert force_field_route(topology, "GFN-FF") == "GFN-FF/SYCART"
    assert force_field_route(topology, "ZAFF") == "ZAFF/SONIC"
    uncertain = replace(topology, reliable=False)
    assert force_field_route(uncertain, "ZAFF") == "MATRIX-GFN2/SYCART"
    with pytest.raises(ValueError, match="MATRIX-GFN2/SYCART"):
        prepare_gfnff_model(uncertain, {})
    with pytest.raises(ValueError, match="OpenMM"):
        force_field_route(topology, "OpenMM")


def test_gfnff_architect_boundary_preserves_native_energy_and_eeq():
    if _complete_water_model is None:
        pytest.skip("experimental GFN2/GFN-FF parity fixture is outside the stable suite")
    from matrix_zaff.gfnff_runtime import GFNFFDynamicsRuntime

    model, topology = _complete_water_model(), _topology()
    expected = GFNFFDynamicsRuntime(model).evaluate(XYZ_BOHR)
    runtime = build_gfnff_runtime(topology, model)
    result = runtime.evaluate(XYZ_BOHR)
    assert result.energy_hartree == expected.energy_hartree
    np.testing.assert_array_equal(result.gradient_hartree_per_bohr, expected.gradient_hartree_per_bohr)
    np.testing.assert_array_equal(result.eeq_charges, expected.eeq_charges)
    assert "architect_construction" not in model
    assert runtime.model["architect_construction"]["topology_sha256"] == topology.fingerprint
    bad = {**model, "topology_bonds": [[0, 1]]}
    with pytest.raises(ValueError, match="connectivity"):
        prepare_gfnff_model(topology, bad)
    with pytest.raises(ValueError, match="total charge"):
        prepare_gfnff_model(replace(topology, charges=(1., 0., 0.)), model)


def test_zaff_family_construction_receives_conserved_typing_and_rejects_stale_chart():
    topology = _topology()
    geometry, previous = _case()
    chart = bind_force_field_chart(geometry.definition, atoms=topology.atoms, oracle_topology=topology.to_dict())
    registry = SonicFamilyRegistry()
    seen = []

    def stretching(context, primitives, reference):
        seen.append((context.fingerprint, primitives[0].identifier))
        # A family factory can type the existing physical form using the full
        # continuous ORACLE bond order, not a generic diagonal SH potential.
        order = context.bond_orders[0][2]
        return ScalarSonicKernel(MorsePotential(.2 * order, reference, 2.))

    registry.register("stretching", stretching)
    spec = SonicTermSpecification("stretching", ("r1",), .96, "typed test catalog")
    objective = build_zaff_sonic_objective(
        topology, chart, geometry.variables, geometry.embedding, specifications=[spec], registry=registry,
        nonbonded_factory=lambda context: previous.nonbonded, nonbonded_only_labels=("r2", "a"))
    value = objective.evaluate([.01, -.02, .03], direction=[.1, .2, -.1])
    assert np.isfinite(value.energy_hartree)
    assert value.execution["architect_construction"]["route"] == "ZAFF/SONIC"
    assert seen == [(topology.fingerprint, "r1")]
    assert "synthons" not in value.execution["architect_construction"]  # compact per-step audit
    with pytest.raises(ValueError, match="different ORACLE"):
        build_zaff_sonic_objective(
            replace(topology, epoch=1), chart, geometry.variables, geometry.embedding,
            specifications=[spec], registry=registry, nonbonded_factory=lambda _: previous.nonbonded)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("stretching", stretching)
    with pytest.raises(ValueError, match="uncovered"):
        registry.build(replace(spec, family="unknown"), topology, ())
    with pytest.raises(ValueError, match="coverage"):
        build_zaff_sonic_objective(
            topology, chart, geometry.variables, geometry.embedding, specifications=[spec], registry=registry,
            nonbonded_factory=lambda _: previous.nonbonded)
