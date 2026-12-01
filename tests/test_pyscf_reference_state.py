import hashlib
import numpy as np
import pytest


@pytest.mark.parametrize('unrestricted', [False, True])
def test_checkpoint_projection_retains_open_shell_symmetry_and_source(unrestricted, tmp_path):
    pyscf = pytest.importorskip('pyscf')
    from matrix_pyscf.reference_state import project_checkpoint_reference
    mol = pyscf.gto.M(atom='O 0 0 0; H 0 0 1', basis='sto-3g', spin=1,
                      symmetry='C2v', verbose=0)
    overlap = mol.intor('int1e_ovlp')
    blocks = {}
    for name, block in zip(mol.irrep_name, mol.symm_orb):
        e, v = np.linalg.eigh(block.T@overlap@block)
        blocks[name] = block@(v*e**-.5)@v.T
    orbitals = np.column_stack([blocks['A1'][:, :3], blocks['B1'],
                                blocks['B2'], blocks['A1'][:, 3:]])
    occ = np.array([2., 2., 2., 2., 1., 0.])
    mo = np.array([orbitals, orbitals]) if unrestricted else orbitals
    occupations = np.array([np.minimum(occ, 1.), np.maximum(occ-1., 0.)]) if unrestricted else occ
    energies = np.zeros_like(occupations)
    checkpoint = tmp_path/'source.chk'
    pyscf.scf.chkfile.dump_scf(mol, str(checkpoint), 0., energies, mo, occupations)
    fingerprint = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    density, counts, provenance = project_checkpoint_reference(
        mol, checkpoint, expected_sha256=fingerprint)
    assert counts['B2'] == (1, 0)
    assert counts['B1'] == (1, 1)
    np.testing.assert_allclose(np.einsum('sij,ji->s', density, overlap), [5., 4.], atol=1.e-12)
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == fingerprint
    assert provenance['sha256'] == fingerprint
    from matrix_pyscf.electronic_sector import checkpoint_electronic_sector, require_common_electronic_sector
    sector = checkpoint_electronic_sector(checkpoint)
    assert sector['determinant_irrep'] == 'B2'
    assert require_common_electronic_sector(sector, sector)['resolved_by_symmetry']
    other = dict(sector, determinant_irrep='B1')
    with pytest.raises(ValueError, match='different symmetry sectors'):
        require_common_electronic_sector(sector, other)
    with pytest.raises(ValueError, match='fingerprint'):
        project_checkpoint_reference(mol, checkpoint, expected_sha256='wrong')
    moved = mol.copy()
    moved.set_geom_('O 0 0 0; H 0 0 1.01', unit='Angstrom')
    with pytest.raises(ValueError, match='identical atoms, geometry'):
        project_checkpoint_reference(moved, checkpoint, expected_sha256=fingerprint)
