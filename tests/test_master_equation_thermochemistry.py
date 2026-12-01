import numpy as np
import pytest
from matrix_kinetics.master_equation.thermochemistry import (
    SpeciesThermochemistry,
    network_thermochemistry,
)
from matrix_kinetics.master_equation.variational_channel import (
    canonical_variational_channel,
    microcanonical_variational_flux,
)
from matrix_kinetics.master_equation.molecular_inputs import MicrocanonicalFlux
from matrix_kinetics.master_equation.states import HC_OVER_KB_CM_K, C_CM_S


def statistical_fixture(temperatures):
    from matrix_chem import Phy, get_physical_constants

    c = get_physical_constants()
    hc = c[Phy.PLANCK] * c[Phy.C_LIGHT]
    gas = c[Phy.BOLTZMANN] * c[Phy.AVOGADRO]
    beta = hc / (c[Phy.BOLTZMANN] * temperatures)
    energy = np.array([0.0, 100.0])
    weight = np.exp(-beta[:, None] * energy)
    q = weight.sum(axis=1)
    mean = weight @ energy / q
    variance = weight @ (energy**2) / q - mean**2
    return dict(
        temperatures_K=temperatures,
        log_partition_vibrational=np.log(q),
        internal_energy_kj_mol=hc * c[Phy.AVOGADRO] * mean / 1000,
        entropy_j_mol_K=gas * (np.log(q) + beta * mean),
        heat_capacity_j_mol_K=gas * beta**2 * variance,
        included_sectors=["SAM", "rotation"],
    )


def test_shared_thermo_network_standard_state_and_absolute_energy_consistency(tmp_path):
    t = np.array([200.0, 400.0])
    statistics = statistical_fixture(t)
    records = {}
    for name, atoms, energy in [("A", ["H"], 0.0), ("B", ["H"], 0.0), ("C", ["H", "H"], -1000.0)]:
        path = tmp_path / (name + ".xyzin")
        path.write_text(
            str(len(atoms))
            + "\nreference\n"
            + "".join(f"{atom} 0 0 {i * 0.75}\n" for i, atom in enumerate(atoms))
        )
        records[name] = SpeciesThermochemistry.from_xyzin(
            name,
            path,
            statistics,
            electronic_energy_cm=energy,
            energy_reference="separated fragments",
        )
    result = network_thermochemistry(records, {"association": {"A": -1, "B": -1, "C": 1}})
    row = result["reactions"]["association"]
    np.testing.assert_allclose(
        row["delta_G_standard_kj_mol"],
        row["delta_H_standard_kj_mol"] - t * row["delta_S_standard_j_mol_K"] / 1000,
        rtol=1e-12,
        atol=1e-10,
    )
    assert row["delta_nu"] == -1 and row["concentration_unit"] == "molecule/cm^3"
    # Changing the pressure standard changes Kp, while dimensioned Kc is invariant.
    from dataclasses import replace

    changed = {key: replace(value, standard_pressure_Pa=200000.0) for key, value in records.items()}
    other = network_thermochemistry(changed, {"association": {"A": -1, "B": -1, "C": 1}})[
        "reactions"
    ]["association"]
    np.testing.assert_allclose(other["log_Kc"], row["log_Kc"])
    np.testing.assert_allclose(other["log_Kp"] - row["log_Kp"], np.log(2))
    changed["A"] = replace(changed["A"], energy_reference="other")
    with pytest.raises(ValueError, match="absolute energy"):
        network_thermochemistry(changed, {"x": {"A": -1, "B": 1}})


def test_one_coordinate_canonical_and_microcanonical_variational_owners():
    t = np.array([200.0, 300.0])
    zeros = np.zeros(2)

    def species(name, logq):
        return SpeciesThermochemistry(name, t, np.array(logq), zeros, zeros, zeros, "zero", 1e5, {})

    reagent = species("R", [0.0, 0.0])
    surfaces = [species("L", [2, 2]), species("TS", [1, 1]), species("P", [3, 3])]
    result = canonical_variational_channel([-1, 0, 1], surfaces, [reagent])
    np.testing.assert_allclose(result["rates"], C_CM_S * t / HC_OVER_KB_CM_K * np.exp(1))
    np.testing.assert_array_equal(result["dividing_surface_indices"], [1, 1])
    energy = [0.0, 1.0, 2.0]
    fluxes = [
        MicrocanonicalFlux(energy, row, "zero", ("SAM",), {})
        for row in [[0, 2, 4], [0, 1, 2], [0, 3, 5]]
    ]
    result = microcanonical_variational_flux([-1, 0, 1], fluxes, source="fixed acquired path")
    np.testing.assert_array_equal(result.crp, [0, 1, 2])
    with pytest.raises(ValueError, match="endpoint"):
        microcanonical_variational_flux([-1, 0, 1], [fluxes[1], fluxes[0], fluxes[2]], source="x")
