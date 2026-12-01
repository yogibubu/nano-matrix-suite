"""Validate general parameter-profile and mixed-derivative assignment rules."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'packages/matrix-gfn2/src')]
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.parameter_profiles import GFN2OnsiteProfile, water_onsite_profile
from matrix_gfn2._mixed_jet import MixedJet


def qualify():
    atoms = ['O', 'H', 'H', 'O', 'H', 'H']
    profile = water_onsite_profile(atoms, [(3, 4, 5)], oxygen_shift_ev=-2.)
    assert profile.atom_shifts_ev == ((3, -2.),)
    base = GFN2Calculator(atoms)
    changed = GFN2Calculator(atoms, onsite_profile=profile)
    from matrix_gfn2.parameters import EV_PER_HARTREE
    for i, number in enumerate(changed.atomic_numbers):
        for shell, record in changed._orbital_parameters[i].items():
            old = base._orbital_parameters[(number, shell)]
            expected = -2. / EV_PER_HARTREE if i == 3 else 0.
            assert abs(record.level_hartree - old.level_hartree - expected) < 1e-14
            assert record.coordination_shift_hartree == old.coordination_shift_hartree
    zero = water_onsite_profile(atoms, [(3, 4, 5)], oxygen_shift_ev=0.)
    assert zero.is_identity
    assert GFN2OnsiteProfile(((3, -2.),), 'other-label').content_sha256 == profile.content_sha256
    invalid = 0
    for fragments in [[(0, 1, 8)], [(0, 1, 2), (0, 4, 5)], [(0, 1, 3)]]:
        try:
            water_onsite_profile(atoms, fragments, oxygen_shift_ev=1.)
        except ValueError:
            invalid += 1
    assert invalid == 3
    scalar = MixedJet(np.array(2.), np.array([1., 2., 3.]), np.array(4.), np.array([5., 6., 7.]))
    jet = MixedJet(np.ones(4), np.zeros((3, 4)), np.zeros(4), np.zeros((3, 4)))
    mask = np.array([True, False, True, False])
    jet[mask] = scalar
    assert np.array_equal(jet.a[:, mask], np.repeat(scalar.a[:, None], 2, axis=1))
    assert np.array_equal(jet.ab[:, mask], np.repeat(scalar.ab[:, None], 2, axis=1))
    vector = MixedJet(np.array([7., 8.]), np.arange(6.).reshape(3, 2), np.ones(2), np.arange(6., 12.).reshape(3, 2))
    jet[mask] = vector
    assert np.array_equal(jet.a[:, mask], vector.a)
    assert np.array_equal(jet.ab[:, mask], vector.ab)
    return dict(passed=True, atom_partition=True, unchanged_element_table=True,
                zero_profile_identity=True, invalid_inputs_rejected=invalid,
                scalar_and_vector_mixed_assignment=True)


if __name__ == '__main__':
    print(json.dumps(qualify(), indent=2))
