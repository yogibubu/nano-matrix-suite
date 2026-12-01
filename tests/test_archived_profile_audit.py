"""Unit-aware archived-profile audit and rejection controls."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

path = Path(__file__).resolve().parents[1]/'benchmarks/vibronic_fcclasses_comparison/audit_archived_profiles.py'
spec = importlib.util.spec_from_file_location('archived_profile_audit', path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ArchivedProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.native, self.archived, self.external = [root/name for name in ('new', 'old', 'external')]
        self.data = np.array([[0., 1.e-12, 1.e-20], [1., 1.e5, 1.e-3], [2., 0., 0.]])
        np.savetxt(self.archived, self.data, header='cm epsilon density')
        np.savetxt(self.native, self.data, header='cm epsilon density')
        np.savetxt(self.external, self.data[:, :2]*[.5, 1.])
        self.case = dict(native=str(self.native), archived_native=str(self.archived),
                         external=str(self.external), external_energy_to_cm=2.,
                         rtol=0., atol=1e-12, maximum_external_peak_error=1e-12)

    def test_units_and_cancellation_tails(self):
        changed = self.data.copy()
        changed[0, 1] += 1e-11
        np.savetxt(self.native, changed, header='cm epsilon density')
        result = audit.audit_case(self.case)
        self.assertTrue(result['passed'])
        self.assertLess(result['native_peak_normalized_change'], 2e-16)
        self.assertEqual(result['comparison_points'], 3)

    def test_reject_changed_physics_and_axis(self):
        changed = self.data.copy()
        changed[1, 1] *= 1.1
        np.savetxt(self.native, changed, header='cm epsilon density')
        with self.assertRaises(AssertionError):
            audit.audit_case(self.case)
        changed = self.data.copy()
        changed[0, 0] += .1
        np.savetxt(self.native, changed, header='cm epsilon density')
        with self.assertRaises(AssertionError):
            audit.audit_case(self.case)

    def test_external_mismatch_is_not_fitted(self):
        np.savetxt(self.external, self.data[:, :2]*[.5, 2.])
        with self.assertRaisesRegex(ValueError, 'acceptance failed'):
            audit.audit_case(self.case)

    def test_reject_nonfinite_and_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            audit.audit_case(self.case | {'rtol': -1.})
        changed = self.data.copy()
        changed[0, 1] = np.nan
        np.savetxt(self.native, changed, header='cm epsilon density')
        with self.assertRaises(ValueError):
            audit.audit_case(self.case)
