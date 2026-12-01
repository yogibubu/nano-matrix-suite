"""Bind kinetic checkpoints to an explicitly identified ARCHITECT surface.

The owner constructs and certifies the surface. This consumer does not fit it,
numerically differentiate it, or infer a ZAFF level from an old filename.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


SCHEMA = 'matrix.kinetics.reactive_surface_binding.v1'
ROUTES = {
    'adiabatic': (
        'matrix.architect.zaff_basin_interpolation.v1',
        'matrix.architect.zaff_interpolation_kinetics_certificate.v1',
    ),
    'evb': (
        'matrix.architect.multistate_zaff_evb.v1',
        'matrix.architect.zaff_evb_kinetics_certificate.v1',
    ),
}
REQUIRED_ARTIFACTS = frozenset({
    'runtime', 'hierarchy', 'parent_fields', 'surface_parameters',
    'path_observations', 'statistical_model',
})


def _binding_hash(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def _validate_binding(binding):
    payload = {key: binding.get(key) for key in ('schema', 'route', 'artifact_sha256')}
    artifacts = payload['artifact_sha256']
    if (payload['schema'] != SCHEMA or payload['route'] not in ROUTES
            or not isinstance(artifacts, dict) or not REQUIRED_ARTIFACTS.issubset(artifacts)
            or any(not isinstance(values, list) or not values
                   or any(not isinstance(value, str) or len(value) != 64
                          or any(c not in '0123456789abcdef' for c in value) for value in values)
                   for values in artifacts.values())
            or binding.get('identity_sha256') != _binding_hash(payload)):
        raise ValueError('complete, self-consistent reactive surface binding required')


def bind_surface_artifacts(route, artifacts):
    """Hash exact input bytes; file locations do not enter the cache identity.

    Each role has one or more files. ``runtime`` must include the ARCHITECT
    implementation and its relevant dependencies. Parent fields and fitted
    parameters are separate from the source PES and measured path observations.
    """
    if route not in ROUTES:
        raise ValueError('declare adiabatic or evb reactive construction')
    if not REQUIRED_ARTIFACTS.issubset(artifacts):
        raise ValueError('incomplete reactive surface artifact roles')
    bound = {}
    for role, paths in sorted(artifacts.items()):
        if isinstance(paths, (str, Path)):
            raise ValueError('each artifact role requires an explicit sequence of files')
        paths = tuple(paths)
        if not paths:
            raise ValueError('empty reactive surface artifact role: ' + role)
        bound[role] = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths]
    payload = dict(schema=SCHEMA, route=route, artifact_sha256=bound)
    return dict(payload, identity_sha256=_binding_hash(payload))


def require_checkpoint_binding(checkpoint, binding):
    """Reject legacy or changed model-derived checkpoints without deleting them."""
    _validate_binding(binding)
    expected = binding['identity_sha256']
    if checkpoint.get('reactive_surface_identity_sha256') != expected:
        raise ValueError('checkpoint belongs to another or unidentified reactive surface')


class ReactiveSurfaceBackend:
    """Common analytic E/G/H consumer for the two distinct owner runtimes.

    Diagnostic surface evaluation is available before certification. Production
    kinetics must call ``require_certified`` with the owner certificate and
    owner-validated parent ladder reports. No old TS quartic is copied here:
    preserving E/G/H alone does not establish equality of third/fourth derivatives.
    """

    def __init__(self, surface, binding):
        _validate_binding(binding)
        route = binding.get('route')
        if route not in ROUTES or binding.get('schema') != SCHEMA:
            raise ValueError('versioned reactive surface binding required')
        if getattr(surface, 'schema', None) != ROUTES[route][0]:
            raise ValueError('surface construction differs from its declared route')
        if not callable(surface) or not tuple(getattr(surface, 'atoms', ())):
            raise ValueError('callable owner surface with explicit atom order required')
        self.surface = surface
        self.binding = json.loads(json.dumps(binding))
        self.atoms = tuple(surface.atoms)

    def require_certified(self, certificate, parent_ladders, *, validate_parent):
        """Use the owner's ladder validator; derivative checks are not rate tests."""
        if (certificate.get('schema') != ROUTES[self.binding['route']][1]
                or certificate.get('passed') is not True
                or not certificate.get('checks')
                or any(value is not True for value in certificate['checks'].values())):
            raise ValueError('passed route-specific ARCHITECT surface certificate required')
        if len(parent_ladders) != len(self.surface.fields) or not callable(validate_parent):
            raise ValueError('one owner-validated ZAFF ladder per parent field required')
        for ladder in parent_ladders:
            validate_parent(ladder)
        return dict(surface_certificate=certificate, parent_ladders=parent_ladders,
                    molecular_rate_qualification=False)

    def __call__(self, xyz):
        xyz = np.asarray(xyz, dtype=float)
        dimension = 3 * len(self.atoms)
        if xyz.shape != (len(self.atoms), 3) or not np.all(np.isfinite(xyz)):
            raise ValueError('finite geometry in the declared atom order required')
        point = self.surface(xyz)
        if any(getattr(point, name, None) is None for name in (
                'energy_hartree', 'gradient_hartree_per_bohr', 'hessian_hartree_per_bohr2')):
            raise ValueError('owner must supply complete analytic energy/gradient/Hessian')
        energy = np.asarray(point.energy_hartree)
        gradient = np.asarray(point.gradient_hartree_per_bohr)
        hessian = np.asarray(point.hessian_hartree_per_bohr2)
        if (energy.shape != () or gradient.shape != (dimension,)
                or hessian.shape != (dimension, dimension)
                or not all(np.all(np.isfinite(item)) for item in (energy, gradient, hessian))
                or not np.allclose(hessian, hessian.T, atol=1e-12, rtol=1e-10)):
            raise ValueError('finite, dimensionally consistent, symmetric analytic jet required')
        return point

    def energy(self, xyz):
        return self(xyz).energy_hartree

    def energy_gradient(self, xyz):
        point = self(xyz)
        return point.energy_hartree, point.gradient_hartree_per_bohr
