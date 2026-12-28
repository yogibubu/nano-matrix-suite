"""Calculated corrections and measured constants retain separate provenance."""
from copy import deepcopy
import json

import numpy as np
import pytest

from matrix_morpheus.contracts import (
    ElectronicCorrection, IsotopologueObservation, RotationalConstants,
)
from matrix_morpheus.gaussian_exchange import observations_with_gaussian_deltavib
from matrix_morpheus.performance import mass_vector_for_observation


@pytest.fixture
def exchange():
    atoms = ('C', 'O', 'H', 'H')
    observation = IsotopologueObservation(
        label='13C', constants=RotationalConstants(281993.04, 37809.107, 33215.941),
        substitutions={1: 13}, weights=RotationalConstants(1., 2., 3.),
        electronic_correction=ElectronicCorrection(1., 2., 3., source='independent response'),
    )
    payload = dict(schema='matrix.morpheus.gaussian_deltavib.v1', units='MHz',
        axes='abc', definition='B0-Be', correction_convention='subtract',
        isotopologues=[dict(label='13C', masses_u=mass_vector_for_observation(atoms, observation).tolist(),
            delta_A_MHz=-3134.9, delta_B_MHz=-140.1, delta_C_MHz=-279.4)])
    return atoms, observation, payload


@pytest.mark.parametrize('wrapped', [False, True])
def test_import_preserves_measured_constants_weights_and_electronic_term(tmp_path, exchange, wrapped):
    atoms, observation, payload = exchange
    text = json.dumps(payload)
    if wrapped:
        text = 'Gaussian output\nBEGIN MORPHEUS JSON\n'+text+'\nEND MORPHEUS JSON\n'
    path = tmp_path/'exchange.out'; path.write_text(text)
    updated, = observations_with_gaussian_deltavib((observation,), path, atoms=atoms)
    assert updated.constants is observation.constants
    assert updated.weights is observation.weights
    assert updated.electronic_correction is observation.electronic_correction
    assert observation.correction.as_tuple() == (0., 0., 0.)
    np.testing.assert_allclose(updated.corrected.as_tuple(),
        np.array(observation.constants.as_tuple()) + [3134.9, 140.1, 279.4] - [1., 2., 3.])


@pytest.mark.parametrize('bad', ['units', 'axes', 'definition', 'correction_convention',
    'schema', 'mass', 'label', 'duplicate', 'nonfinite'])
def test_incompatible_export_is_rejected(tmp_path, exchange, bad):
    atoms, observation, payload = exchange
    payload = deepcopy(payload)
    if bad == 'mass':
        payload['isotopologues'][0]['masses_u'][0] = 12.
    elif bad == 'label':
        payload['isotopologues'][0]['label'] = 'parent'
    elif bad == 'duplicate':
        payload['isotopologues'] *= 2
    elif bad == 'nonfinite':
        payload['isotopologues'][0]['delta_A_MHz'] = float('nan')
    else:
        payload[bad] = 'incompatible'
    path = tmp_path/'exchange.json'; path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        observations_with_gaussian_deltavib((observation,), path, atoms=atoms)


def test_two_exports_require_explicit_selection(tmp_path, exchange):
    atoms, observation, payload = exchange
    block = 'BEGIN MORPHEUS JSON\n'+json.dumps(payload)+'\nEND MORPHEUS JSON\n'
    path=tmp_path/'two.out'; path.write_text(block*2)
    with pytest.raises(ValueError, match='exactly one'):
        observations_with_gaussian_deltavib((observation,), path, atoms=atoms)
