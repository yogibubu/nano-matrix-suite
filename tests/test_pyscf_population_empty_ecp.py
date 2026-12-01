import numpy as np
import pytest


def test_empty_checkpoint_ecp_table_is_normalized_without_mutating_molecule():
    pyscf = pytest.importorskip('pyscf')
    from matrix_pyscf.population import _neutral_proatom_density_matrices
    mol = pyscf.gto.M(atom='H 0 0 0', basis='sto-3g', spin=1, verbose=0)
    mol._ecpbas = np.array([], dtype=np.int32)
    original_overlap = mol.intor('int1e_ovlp')

    class AtomicReader:
        @staticmethod
        def get_atm_nrhf(atomic_mol):
            assert atomic_mol is not mol
            assert atomic_mol._ecpbas.shape == (0, pyscf.gto.mole.BAS_SLOTS)
            return {'H': (0., np.zeros(1), np.eye(1), np.ones(1))}

    density, = _neutral_proatom_density_matrices(mol, AtomicReader)
    np.testing.assert_array_equal(density, np.ones((1, 1)))
    assert mol._ecpbas.shape == (0,)
    np.testing.assert_array_equal(mol.intor('int1e_ovlp'), original_overlap)
