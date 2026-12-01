import numpy as np

from matrix_core import (
    FROZEN_KEYMAKER_STAGES,
    build_molecule_scientific_report,
    validate_frozen_keymaker_stage_sequence,
    validate_hessian_ped_invariants,
)
from matrix_cypher import deduplicate_exact_equivalent_structure_records


def test_glycine_frozen_protocol_reaches_final_report():
    assert validate_frozen_keymaker_stage_sequence(FROZEN_KEYMAKER_STAGES, allow_prefix=False) == FROZEN_KEYMAKER_STAGES
    records = [
        {"id": "gly-I", "basin": "I", "medoid": True, "atoms": ["N", "C"],
         "coordinates_angstrom": [[0, 0, 0], [0, 0, 1.45]], "energy_xtb": -100.0, "energy_l0": -99.9,
         "frequencies_cm1": [20.0, 100.0, 1200.0, 1300.0, 1400.0, 1500.0],
         "h_bonds": ["NH2--O=C"], "classification": "minimum"},
        {"id": "gly-II", "basin": "II", "medoid": True, "atoms": ["N", "C"],
         "coordinates_angstrom": [[0, 0, 0], [0, 0, 1.45]], "energy_xtb": -99.8, "energy_l0": -99.7,
         "frequencies_cm1": [-61.0, 100.0, 1200.0, 1300.0, 1400.0, 1500.0],
         "h_bonds": ["OH--N"], "classification": "transition_state_candidate"},
    ]
    reduced = deduplicate_exact_equivalent_structure_records(records, (), tolerance_angstrom=0.005)
    assert reduced.unique_count == 1
    report = build_molecule_scientific_report(
        molecule_id="glycine",
        records=[{key: value for key, value in row.items() if key not in {"atoms", "coordinates_angstrom"}} for row in records],
        protocol_stages=FROZEN_KEYMAKER_STAGES,
    )
    hessian = validate_hessian_ped_invariants(
        atom_count=2,
        cartesian_hessian=np.eye(6),
        sonic_hessian=np.eye(6),
        frequencies_cartesian_cm1=[20, 100, 1200, 1300, 1400, 1500],
        frequencies_sonic_cm1=[20, 100, 1200, 1300, 1400, 1500],
    )
    assert report["counts"]["transition_states"] == 1
    assert hessian["valid"] is True
