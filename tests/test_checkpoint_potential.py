import hashlib
import numpy as np
import pytest


@pytest.mark.parametrize('unrestricted',[False,True])
def test_native_saved_density_probes_match_independent_rinv_integrals(tmp_path,unrestricted):
    pyscf=pytest.importorskip('pyscf')
    from matrix_pyscf.checkpoint_potential import checkpoint_electrostatic_potential
    mol=pyscf.gto.M(atom='He 0 0 0',basis='sto-3g',verbose=0)
    coeff=np.ones((1,1));occ=np.array([2.])
    if unrestricted:coeff=np.array([coeff,coeff]);occ=np.array([[1.],[1.]])
    path=tmp_path/'source.chk';pyscf.scf.chkfile.dump_scf(mol,str(path),0.,np.zeros_like(occ),coeff,occ)
    fingerprint=hashlib.sha256(path.read_bytes()).hexdigest()
    points=np.array([[2.,0.,0.],[0.,3.,0.],[.2,.3,4.]])
    values,report=checkpoint_electrostatic_potential(path,points,expected_sha256=fingerprint,batch_size=2)
    expected=[]
    for point in points:
        with mol.with_rinv_origin(point):
            expected.append(2/np.linalg.norm(point)-2*mol.intor('int1e_rinv')[0,0])
    np.testing.assert_allclose(values,expected,atol=2.e-13,rtol=1.e-10)
    assert report['new_scf_calculations']==0
    assert hashlib.sha256(path.read_bytes()).hexdigest()==fingerprint
    with pytest.raises(ValueError,match='fingerprint'):
        checkpoint_electrostatic_potential(path,points,expected_sha256='wrong')
    with pytest.raises(ValueError,match='coincide'):
        checkpoint_electrostatic_potential(path,np.zeros((1,3)))
