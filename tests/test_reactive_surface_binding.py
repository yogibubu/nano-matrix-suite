from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_kinetics.reactive_surface_binding import (
    REQUIRED_ARTIFACTS, ROUTES, ReactiveSurfaceBackend, bind_surface_artifacts,
    require_checkpoint_binding,
)


@pytest.fixture
def artifacts(tmp_path):
    result = {}
    for role in REQUIRED_ARTIFACTS:
        path = tmp_path / (role + '.json')
        path.write_text(role)
        result[role] = [path]
    return result


def test_constructions_have_distinct_cache_identities(artifacts):
    a = bind_surface_artifacts('adiabatic', artifacts)
    b = bind_surface_artifacts('evb', artifacts)
    assert a['identity_sha256'] != b['identity_sha256']


@pytest.mark.parametrize('role', sorted(REQUIRED_ARTIFACTS))
def test_every_model_component_invalidates_cache(artifacts, role):
    binding = bind_surface_artifacts('adiabatic', artifacts)
    checkpoint = {'reactive_surface_identity_sha256': binding['identity_sha256']}
    require_checkpoint_binding(checkpoint, binding)
    artifacts[role][0].write_text('changed bytes')
    with pytest.raises(ValueError, match='another or unidentified'):
        require_checkpoint_binding(checkpoint, bind_surface_artifacts('adiabatic', artifacts))


def test_legacy_unbound_checkpoint_is_preserved_but_not_reused(artifacts):
    checkpoint = {'frequencies_cm': [100.]}
    with pytest.raises(ValueError):
        require_checkpoint_binding(checkpoint, bind_surface_artifacts('evb', artifacts))
    assert checkpoint == {'frequencies_cm': [100.]}


def test_changed_route_cannot_keep_old_digest(artifacts):
    binding = bind_surface_artifacts('adiabatic', artifacts)
    checkpoint = {'reactive_surface_identity_sha256': binding['identity_sha256']}
    binding['route'] = 'evb'
    with pytest.raises(ValueError, match='self-consistent'):
        require_checkpoint_binding(checkpoint, binding)


@pytest.mark.parametrize('route', ROUTES)
def test_analytic_owner_contract(artifacts, route):
    class Surface:
        atoms = ('H',)
        schema = ROUTES[route][0]
        fields = (None, None)

        def __call__(self, xyz):
            return SimpleNamespace(energy_hartree=float(np.sum(xyz**2) / 2),
                gradient_hartree_per_bohr=xyz.ravel(), hessian_hartree_per_bohr2=np.eye(3))

    backend = ReactiveSurfaceBackend(Surface(), bind_surface_artifacts(route, artifacts))
    x = np.array([[1., 2., 3.]])
    assert backend.energy(x) == 7.
    assert np.array_equal(backend.energy_gradient(x)[1], x.ravel())
    certificate = dict(schema=ROUTES[route][1], passed=True, checks={'analytic_derivatives': True})
    validated = []
    result = backend.require_certified(certificate, ['parent_a', 'parent_b'],
        validate_parent=validated.append)
    assert validated == ['parent_a', 'parent_b']
    assert not result['molecular_rate_qualification']
    wrong = deepcopy(certificate)
    wrong['schema'] = ROUTES['evb' if route == 'adiabatic' else 'adiabatic'][1]
    with pytest.raises(ValueError):
        backend.require_certified(wrong, ['a', 'b'], validate_parent=validated.append)


def test_missing_analytic_hessian_is_not_replaced_by_finite_differences(artifacts):
    class Incomplete:
        atoms = ('H',)
        schema = ROUTES['evb'][0]

        def __call__(self, xyz):
            return SimpleNamespace(energy_hartree=0., gradient_hartree_per_bohr=np.zeros(3))

    backend = ReactiveSurfaceBackend(Incomplete(), bind_surface_artifacts('evb', artifacts))
    with pytest.raises(ValueError, match='complete analytic'):
        backend(np.zeros((1, 3)))


def test_parent_validation_failure_propagates(artifacts):
    surface = SimpleNamespace(atoms=('H',), schema=ROUTES['evb'][0], fields=(None, None))
    surface = type('Surface', (), dict(__call__=lambda self, x: None,
        atoms=surface.atoms, schema=surface.schema, fields=surface.fields))()
    backend = ReactiveSurfaceBackend(surface, bind_surface_artifacts('evb', artifacts))
    def reject(_):
        raise ValueError('old hierarchy')
    with pytest.raises(ValueError, match='old hierarchy'):
        backend.require_certified(dict(schema=ROUTES['evb'][1], passed=True, checks={'jet': True}),
            ['a', 'b'], validate_parent=reject)
