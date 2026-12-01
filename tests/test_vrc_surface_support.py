import numpy as np
from matrix_kinetics.vrc_tst import CanonicalVRC, RigidFragment, PivotFacet


def test_support_detects_an_unseen_direction_without_modifying_energies():
    atom = RigidFragment([[0., 0., 0.]], [12.])
    def potential(x):
        # The fixed body z axis is only a diagnostic fixture, not a molecular
        # PES. Half the sphere has the deliberately wrong deep energy.
        return np.where(x[:, 1, 2] > 0, -.02, -.001)
    engine = CanonicalVRC(atom, atom, potential, potential_id='support-test',
                          rotationally_invariant=True)
    facet = PivotFacet((0., 0., 0.), (0., 0., 0.), 3.)
    result = engine.check_surface_support([[facet]], minimum_energy_hartree=-.005,
                                          energy_tolerance_hartree=.0001, power=5)
    assert not result['surface_support_pass']
    assert result['facets'][0]['minimum_hartree'] == -.02
    assert result['facets'][0]['violations'] == 16
    assert engine.evaluated_configurations == 32
    engine.check_surface_support([[facet]], minimum_energy_hartree=-.03,
                                 energy_tolerance_hartree=0., power=5)
    assert engine.evaluated_configurations == 32  # exact cache reuse


def test_internal_facet_is_not_misreported_as_missing_support():
    atom = RigidFragment([[0., 0., 0.]], [12.])
    engine = CanonicalVRC(atom, atom, lambda x:np.zeros(len(x)),
                          potential_id='zero', rotationally_invariant=True)
    facets = [PivotFacet((0., 0., 0.), (0., 0., 0.), radius) for radius in (2., 4.)]
    result = engine.check_surface_support([facets], minimum_energy_hartree=0.,
                                          energy_tolerance_hartree=0., power=5)
    assert result['surface_support_pass']
    assert [v['evaluated'] for v in result['facets']] == [0, 32]
