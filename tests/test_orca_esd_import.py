"""Phase, complex-operator and malformed-data checks for the ESD importer."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
import tempfile
import numpy as np
from matrix_orca.esd import _blocked_matrix, read_esd_harmonic_data, audit_esd_derivative_displacements


class ESDImportTests(TestCase):
    def test_blocked_matrix_and_rejection(self):
        lines = ['$m', '2 2', '0', '0 1.0D+00', '1 0.0', '1', '0 0.0', '1 -1.0']
        np.testing.assert_equal(_blocked_matrix(lines, '$m'), np.diag([1., -1.]))
        with self.assertRaises(ValueError):
            _blocked_matrix(lines[:-1], '$m')
        with self.assertRaises(ValueError):
            _blocked_matrix(['$m', '1 2', '0 0', '0 1.0 2.0'], '$m')

    def test_stored_phase_and_complex_derivatives(self):
        # Deliberately negative final eigenvector: re-diagonalization would
        # discard the phase shared with the transition derivative.
        a = SimpleNamespace(atomic_numbers=np.array([1]), masses_amu=np.ones(1),
            harmonic_frequencies_cm=np.array([100.]),
            cartesian_coordinates_bohr=np.array([[1., 0., 0.]]))
        b = SimpleNamespace(**{**vars(a), 'harmonic_frequencies_cm': np.array([400.]),
                              'cartesian_coordinates_bohr': np.zeros((1, 3))})
        matrix = '$eigenvectors_mass_weighted_hessian\n3 1\n0\n0 {sign}.0\n1 0.0\n2 0.0\n'
        summary = '''ORCA ESD FINISHED WITHOUT ERROR
***Everything is set
Adiabatic energy difference: 12000.0
Maximum time: 512.0
Number of points: 4096
Inhomogeneous linewidth is: 100.0
Reference transition dipole
(1.0 2.0) (3.0 4.0) (5.0 6.0)
Calculating correlation function:
'''
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder)/name for name in ('gs.hess', 'es.hess', 'run.out')]
            paths[0].write_text(matrix.format(sign='1'))
            paths[1].write_text(matrix.format(sign='-1') +
                '$transition_dipole_derivatives\n1\n1.0 2.0 3.0 4.0 5.0 6.0\n')
            paths[2].write_text(summary)
            with patch('matrix_orca.esd.hessian_input_from_orca_hessian_file', side_effect=[a, b]):
                data = read_esd_harmonic_data(*paths)
            np.testing.assert_equal(data.mode_map, [[-1.]])
            np.testing.assert_allclose(data.final_gradient_dimensionless_au[:, 0],
                np.array([1+2j, 3+4j, 5+6j])*np.sqrt(219474.6313705/400.))
            np.testing.assert_equal(data.reference_dipole_au, [1+2j, 3+4j, 5+6j])
            scale = 5140.487143715055 / np.sqrt(219474.6313705)
            np.testing.assert_allclose(data.final_shift_dimensionless, [-20 / scale])
            self.assertEqual(data.input_time_step_fs, .125)
            with patch('matrix_orca.esd.hessian_input_from_orca_hessian_file',side_effect=[a,b]):
                exact=read_esd_harmonic_data(*paths,electronic_gap_cm=12000.004)
                self.assertEqual(exact.electronic_gap_cm,12000.004)
            with patch('matrix_orca.esd.hessian_input_from_orca_hessian_file',side_effect=[a,b]):
                with self.assertRaises(ValueError):read_esd_harmonic_data(*paths,electronic_gap_cm=12001.)
            plus=.01*data.final_gradient_dimensionless_au[:,0]
            pairs=[]
            for sign,vector in [('+',plus),('-',-plus)]:
                components=', '.join(f'({v.real:.17g} {v.imag:.17g})' for v in vector)
                pairs.append(f'<<Displacing mode 1 ({sign})>>  tdip = '+components)
            paths[2].write_text(summary+'\n'.join(pairs))
            audit=audit_esd_derivative_displacements(data,paths[2],dimensionless_step=.01)
            self.assertLess(audit['maximum_derivative_difference_au'],1e-13)
            self.assertEqual(audit['central_displacements_read'],2)
            with self.assertRaises(ValueError):
                audit_esd_derivative_displacements(data,paths[0],dimensionless_step=.01)
            paths[2].write_text(summary.replace('4096', '0'))
            with patch('matrix_orca.esd.hessian_input_from_orca_hessian_file', side_effect=[a, b]):
                with self.assertRaises(ValueError):
                    read_esd_harmonic_data(*paths)


if __name__ == '__main__':
    main()
