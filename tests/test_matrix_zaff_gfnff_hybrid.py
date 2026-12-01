from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from matrix_architect import (
    GfnffPreparedCoordinationLayer,
    GfnffPreparedEEQLayer,
    GfnffPreparedNCILayer,
    GfnffPreparedValenceLayer,
    attach_gfnff_components_to_zaff,
    compile_zaff_seed_model,
)
from matrix_zaff import GFNFFNCIModel, GFNFFValenceModel, ZaffSeedDynamicsRuntime
from matrix_zaff.nonbonded import BOHR_TO_ANGSTROM


def _coordinates() -> np.ndarray:
    return np.asarray(
        (
            (0.00, 0.00, 0.00),
            (1.45, 0.10, 0.00),
            (2.65, -0.20, 0.15),
            (3.85, 0.25, -0.10),
        )
    )


def _valence() -> GfnffPreparedValenceLayer:
    return GfnffPreparedValenceLayer(
        angle_atoms=((0, 1, 2),),
        angle_parameters=np.asarray(((1.9, 0.2, 9.0, 9.0),)),
        torsion_atoms=((0, 1, 2, 3),),
        torsion_parameters=np.asarray(((3.0, 3.0, 0.0, 0.03, 9.0, 9.0, 9.0),)),
        special_torsion_atoms=((0, 1, 2, 3),),
        special_torsion_amplitudes_hartree=np.asarray((3.75e-4,)),
    )


def _nci(*, certified: bool = True) -> GfnffPreparedNCILayer:
    return GfnffPreparedNCILayer(
        hydrogen_bond_atoms=np.asarray(((0, 1, 2, -1, -1, -1, -1),)),
        hydrogen_bond_parameters=np.asarray(
            (
                (
                    1,
                    0.8,
                    2.5,
                    4.0,
                    25.0,
                    2.0,
                    0.8,
                    0.5,
                    0.6,
                    0.7,
                    0.8,
                    0,
                    0,
                    3,
                    0,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ),
            )
        ),
        halogen_bond_atoms=np.asarray(((0, 1, 3),)),
        halogen_bond_parameters=np.asarray(
            ((0.4, 3.0, 4.0, 25.0, 2.0, 0.8, 1.0),)
        ),
        bonded_atm_atoms=np.asarray(((0, 2, 3),)),
        bonded_atm_amplitudes_hartree_bohr9=np.asarray((0.02,)),
        coverage_certified=certified,
    )


def _eeq_layers() -> tuple[GfnffPreparedCoordinationLayer, GfnffPreparedEEQLayer]:
    return (
        GfnffPreparedCoordinationLayer(np.asarray((1.15, 1.30, 1.25, 1.20))),
        GfnffPreparedEEQLayer(
            electronegativities_hartree=np.asarray((1.20, 1.34, 1.48, 1.27)),
            cn_coefficients_hartree=np.asarray((0.08, 0.11, 0.07, 0.09)),
            gaussian_alpha_bohr2=np.asarray((1.10, 1.35, 1.22, 1.16)),
            hardness_hartree=np.asarray((0.42, 0.48, 0.45, 0.44)),
            fragment_ids=np.zeros(4, dtype=np.intp),
            fragment_charges=np.asarray((0.0,)),
            tolerance=2.0e-13,
        ),
    )


def test_architect_attaches_only_selected_gfnff_families_to_zaff() -> None:
    seed = compile_zaff_seed_model(("C", "C", "O", "F"), _coordinates())
    coordination, eeq = _eeq_layers()
    hybrid = attach_gfnff_components_to_zaff(
        seed,
        components=("qeq", "special_torsions", "hbond", "xbond"),
        coordination=coordination,
        eeq=eeq,
        valence=_valence(),
        nci=_nci(),
    )

    assert hybrid["functional_profile"] == seed["functional_profile"]
    assert hybrid["zaff_gfnff_components"]["enabled"] == [
        "eeq",
        "special_torsion",
        "hydrogen_bond",
        "halogen_bond",
    ]
    assert hybrid["gfnff_valence"]["angle_atoms"] == []
    assert hybrid["gfnff_valence"]["torsion_atoms"] == []
    assert hybrid["gfnff_valence"]["special_torsion_atoms"] == [[0, 1, 2, 3]]
    assert hybrid["gfnff_nci"]["bonded_atm_atoms"] == []
    assert hybrid["zaff_gfnff_components"]["bonded_atm"] is False

    hydrogen_only = attach_gfnff_components_to_zaff(
        seed,
        components=("hbond",),
        nci=_nci(),
    )
    assert hydrogen_only["gfnff_nci"]["hydrogen_bond_atoms"]
    assert hydrogen_only["gfnff_nci"]["halogen_bond_atoms"] == []

    halogen_only = attach_gfnff_components_to_zaff(
        seed,
        components=("xbond",),
        nci=_nci(),
    )
    assert halogen_only["gfnff_nci"]["hydrogen_bond_atoms"] == []
    assert halogen_only["gfnff_nci"]["halogen_bond_atoms"]


def test_special_torsion_and_h_x_bonds_add_exact_energy_gradient_and_hvp() -> None:
    coordinates = _coordinates()
    seed = compile_zaff_seed_model(("C", "C", "O", "F"), coordinates)
    hybrid = attach_gfnff_components_to_zaff(
        seed,
        components=("special_torsion", "hydrogen_bond", "halogen_bond"),
        valence=_valence(),
        nci=_nci(),
    )
    base_runtime = ZaffSeedDynamicsRuntime(seed)
    hybrid_runtime = ZaffSeedDynamicsRuntime(hybrid)
    base = base_runtime.evaluate(coordinates)
    result = hybrid_runtime.evaluate(coordinates)
    coordinates_bohr = coordinates / BOHR_TO_ANGSTROM
    valence = GFNFFValenceModel.from_record(hybrid["gfnff_valence"])
    nci = GFNFFNCIModel.from_record(hybrid["gfnff_nci"])
    correction_valence = valence.evaluate(coordinates_bohr)
    correction_nci = nci.evaluate(coordinates_bohr)

    assert result.energy_hartree - base.energy_hartree == pytest.approx(
        correction_valence.energy_hartree + correction_nci.energy_hartree,
        abs=2.0e-14,
    )
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr - base.gradient_hartree_per_bohr,
        correction_valence.gradient_hartree_per_bohr
        + correction_nci.gradient_hartree_per_bohr,
        atol=3.0e-13,
        rtol=3.0e-12,
    )
    direction = np.arange(12, dtype=float).reshape(4, 3) / 100.0
    np.testing.assert_allclose(
        hybrid_runtime.hessian_vector_product(coordinates, direction)
        - base_runtime.hessian_vector_product(coordinates, direction),
        valence.hessian_vector_product(coordinates_bohr, direction)
        + nci.hessian_vector_product(coordinates_bohr, direction),
        atol=5.0e-12,
        rtol=5.0e-10,
    )


def test_gfnff_eeq_replaces_zaff_charge_model_and_has_consistent_derivatives() -> None:
    coordinates = _coordinates()
    seed = compile_zaff_seed_model(("C", "C", "O", "F"), coordinates)
    coordination, eeq = _eeq_layers()
    hybrid = attach_gfnff_components_to_zaff(
        seed,
        components=("eeq",),
        coordination=coordination,
        eeq=eeq,
    )
    runtime = ZaffSeedDynamicsRuntime(hybrid)
    result = runtime.evaluate(coordinates)
    assert result.execution["zaff_gfnff_components"] == ("eeq",)
    assert "GAUSSIAN_EEQ" in result.execution["electrostatic_backend"]
    assert result.execution["electrostatic_evaluation_count"] == 0
    assert result.execution["gfnff_eeq_evaluation_count"] == 1

    direction = np.asarray(
        (
            (0.10, -0.04, 0.03),
            (-0.08, 0.05, 0.02),
            (0.03, -0.06, 0.07),
            (-0.02, 0.08, -0.05),
        )
    )
    step = 2.0e-5
    plus = ZaffSeedDynamicsRuntime(hybrid).evaluate(
        coordinates + step * direction * BOHR_TO_ANGSTROM
    )
    minus = ZaffSeedDynamicsRuntime(hybrid).evaluate(
        coordinates - step * direction * BOHR_TO_ANGSTROM
    )
    assert result.gradient_hartree_per_bohr @ direction.reshape(-1) == pytest.approx(
        (plus.energy_hartree - minus.energy_hartree) / (2.0 * step),
        abs=4.0e-9,
    )
    np.testing.assert_allclose(
        runtime.hessian_vector_product(coordinates, direction),
        (plus.gradient_hartree_per_bohr - minus.gradient_hartree_per_bohr)
        / (2.0 * step),
        atol=2.0e-7,
        rtol=3.0e-6,
    )


def test_zaff_gfnff_hybrid_rejects_missing_or_tampered_component_records() -> None:
    seed = compile_zaff_seed_model(("C", "C", "O", "F"), _coordinates())
    with pytest.raises(ValueError, match="certified NCI"):
        attach_gfnff_components_to_zaff(
            seed,
            components=("hbond",),
            nci=_nci(certified=False),
        )

    hybrid = attach_gfnff_components_to_zaff(
        seed,
        components=("hbond",),
        nci=_nci(),
    )
    tampered = deepcopy(hybrid)
    tampered["gfnff_nci"]["bonded_atm_atoms"] = [[0, 2, 3]]
    tampered["gfnff_nci"]["bonded_atm_amplitudes_hartree_bohr9"] = [0.02]
    with pytest.raises(ValueError, match="bonded ATM"):
        ZaffSeedDynamicsRuntime(tampered)

    with pytest.raises(ValueError, match="must match the compiled artifact"):
        ZaffSeedDynamicsRuntime(hybrid, charge_response_model="gfnff_eeq")
