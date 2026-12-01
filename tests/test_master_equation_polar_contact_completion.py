"""Shared geometric contact fields preserve periodic E/G/H and round trips."""
from pathlib import Path
import importlib.util
import sys
import numpy as np
import pytest
from matrix_dvr.anchored_periodic_eg import fit_anchored_periodic_eg
from matrix_dvr.contact_periodic_eg import ContactCorrectedPeriodicEG

ROOT = Path(__file__).resolve().parents[1]
NAME = 'matrix_zaff.rigid_orbit_contact'
spec = importlib.util.spec_from_file_location(NAME, ROOT / 'packages/matrix-zaff/src/matrix_zaff/rigid_orbit_contact.py')
OWNER = importlib.util.module_from_spec(spec)
sys.modules[NAME] = OWNER
spec.loader.exec_module(OWNER)


def model(translation_only=True):
    return OWNER.RigidOrbitContactPotential(
        [[-1., 0., 0.], [0., 0., 0.], [2., .5, .2], [2.6, .8, .4]],
        (2, 3), [0., 0., 1.], [0., 0., 0.], [2., .5, .2],
        (dict(family='exp', pair=[0, 2], amplitude_cm=12., reference_A=2., width_A_inverse=1.3,
              angle=[0, 1, 2], angular_power=2, cosine_offset=1.),
         dict(family='inverse', pair=[0, 3], amplitude_cm=-.7, reference_A=1., power=6)),
        translation_only,
    )


@pytest.mark.parametrize('translation_only', [True, False])
def test_contact_orbit_analytic_jets_and_serialization(translation_only):
    field = model(translation_only)
    q = np.array([.14, .52, 1.6, 2.8, 4.5])
    step = 1e-5
    np.testing.assert_allclose(field.evaluate(q, derivative=1),
        (field.evaluate(q + step) - field.evaluate(q - step)) / (2 * step), rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(field.evaluate(q, derivative=2),
        (field.evaluate(q + step, derivative=1) - field.evaluate(q - step, derivative=1)) / (2 * step),
        rtol=1e-7, atol=1e-6)
    copied = OWNER.RigidOrbitContactPotential.from_dict(field.to_dict())
    assert copied.evaluate(0.) == 0.
    for order in (0, 1, 2):
        np.testing.assert_allclose(copied.evaluate(q, derivative=order), field.evaluate(q, derivative=order))
        np.testing.assert_allclose(field.evaluate(q + 2 * np.pi, derivative=order),
                                   field.evaluate(q, derivative=order), atol=1e-10)


def test_contact_and_existing_residual_keep_reference_twojet():
    contact = model()
    q = np.array([0., .5, 1.4, 2.2, 3.7, 5.1])
    correction, _ = fit_anchored_periodic_eg(q, 3 * (1 - np.cos(q)) ** 2, None,
        reference_energy_cm=0., reference_torque_cm=0., reference_curvature_cm=0., fourier_degree=3)
    field = ContactCorrectedPeriodicEG(contact, correction)
    copied = ContactCorrectedPeriodicEG.from_dict(field.to_dict())
    np.testing.assert_allclose(copied.evaluate(q), contact.evaluate(q) + 3 * (1 - np.cos(q)) ** 2, atol=1e-9)
    for order in (0, 1, 2):
        assert abs(field.evaluate(0., derivative=order) - contact.evaluate(0., derivative=order)) < 1e-12


def test_contact_orbit_rejects_invalid_axis_and_collision():
    data = model().to_dict()
    data['axis'] = [0., 0., 2.]
    with pytest.raises(ValueError, match='unit rotation axis'):
        OWNER.RigidOrbitContactPotential.from_dict(data)
    data = model().to_dict()
    data['terms'][0]['pair'] = [1, 1]
    with pytest.raises(ValueError, match='coincident'):
        OWNER.RigidOrbitContactPotential.from_dict(data).evaluate(.3)
