import numpy as np

from matrix_architect.seed_compiler import compile_zaff_seed_model
from matrix_chem.topology.covalent_radii import covalent_radius
from matrix_chem.topology.elements import atomic_symbol
from matrix_zaff import zaff_periodic_element_prior
from matrix_zaff.seed_runtime import evaluate_zaff_seed_model


def test_zaff_fast_complete_periodic_table_diatomic_gold() -> None:
    for atomic_number in range(1, 119):
        symbol = atomic_symbol(atomic_number)
        distance = 2.0 * float(covalent_radius(atomic_number))
        coordinates = np.asarray(((0.0, 0.0, 0.0), (distance, 0.0, 0.0)))
        prior = zaff_periodic_element_prior(atomic_number)
        assert prior.atomic_number == atomic_number
        assert prior.vdw_radius_angstrom > 0.0
        assert prior.vdw_well_depth_kcal_per_mol > 0.0
        model = compile_zaff_seed_model((symbol, symbol), coordinates)
        assert len(model["bonds"]) == 1
        assert len(model["nonbonded_atoms"]) == 2
        result = evaluate_zaff_seed_model(
            model, coordinates, zoom_level="FAST_RIGID_TORSIONAL"
        )
        assert np.isfinite(result.energy_hartree)


def test_zaff_fast_complete_periodic_table_angle_torsion_gold() -> None:
    for atomic_number in range(2, 119):
        symbol = atomic_symbol(atomic_number)
        distance = 2.0 * float(covalent_radius(atomic_number))
        coordinates = distance * np.asarray(
            (
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (1.5, 0.866, 0.0),
                (2.0, 1.166, 0.812),
            )
        )
        model = compile_zaff_seed_model((symbol,) * 4, coordinates)
        assert len(model["bonds"]) == 3
        assert len(model["angles"]) == 2
        assert len(model["torsions"]) == 1
        result = evaluate_zaff_seed_model(
            model, coordinates, zoom_level="FAST_RIGID_TORSIONAL"
        )
        assert np.isfinite(result.energy_hartree)

