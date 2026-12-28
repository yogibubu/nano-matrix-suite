"""Reject the actual harmonic-anchor routing error without numerical work."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    'native_parent_contract', Path(__file__).resolve().parents[1] /
    'packages/matrix-architect/src/matrix_architect/native_parent_contract.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
validate = module.validate_native_parent_contract


class NativeParentContractTests(unittest.TestCase):
    def test_reference_hessian_certificate_is_not_a_displaced_pes(self):
        anchor = dict(canonical_field=dict(
            model='ZAFF_COMPILED_HARMONIC_PLUS_INTERNAL_ANHARMONIC_V2',
            anharmonic_model=dict(status='PLANNED'),metadata={}))
        with self.assertRaisesRegex(ValueError, 'Cartesian harmonic anchor'):
            validate(anchor)
        with self.assertRaisesRegex(ValueError, 'Cartesian harmonic anchor'):
            validate(dict(frozen_parent_artifact=anchor))

    def test_physical_parent_takes_precedence_over_stale_outer_metadata(self):
        validate(dict(canonical_field=dict(metadata={}),
                      frozen_parent_artifact=dict(canonical_anchor={'metadata': {}},
                                                  parent_model={'atoms': ['H','H']})))

    def test_explicit_seed_and_file_backed_parents_keep_existing_routes(self):
        validate(dict(canonical_field=dict(metadata=dict(diagonal_seed_model={'atoms': ['H','H']}))))
        validate(dict(parent_model={'atoms': ['H','H']}))
        validate(dict(canonical_field=dict(metadata={}),frozen_parent_candidate='verified-parent.json'))


if __name__ == '__main__':
    unittest.main()
