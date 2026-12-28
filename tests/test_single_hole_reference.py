"""A degenerate pair changes its representation, never its determinant."""
import numpy as np
import pytest
from matrix_pyscf.single_hole_reference import single_hole_seed,restore_single_hole_ci,linear_pi_pair


def test_partner_rotation_preserves_both_spin_densities():
    mo=np.linalg.qr(np.random.default_rng(17).normal(size=(9,9)))[0]
    projection=np.zeros((9,2));projection[:4,0]=np.array([.2,.4,.3,.1]);projection[4,1]=1
    rotated,ci,proof=single_hole_seed(mo,4,projection)
    np.testing.assert_allclose(rotated.T@rotated,np.eye(9),atol=1e-14)
    # Source: four closed orbitals plus one alpha singly occupied orbital.
    # Expanded seed: three core pairs, one active pair and the same open orbital.
    for n in (4,5):
        np.testing.assert_allclose(rotated[:,:n]@rotated[:,:n].T,mo[:,:n]@mo[:,:n].T,atol=1e-14)
    np.testing.assert_array_equal(ci,[[1.,0.]])
    assert proof['active_electrons']==[2,1]


def test_partner_rotation_preserves_each_orbital_symmetry():
    mo=np.eye(7);labels=np.array([0,1,0,1,0,0,1]);p=np.zeros((7,2));p[[1,3],0]=[.6,.8];p[4,1]=1
    rotated,_,proof=single_hole_seed(mo,4,p,orbital_symmetry=labels)
    for column in rotated.T:
        assert len(set(labels[np.flatnonzero(abs(column)>1e-12)]))==1
    assert proof['partner_symmetry']==1


def test_single_hole_ci_restore_retains_the_complete_density():
    from pyscf.fci.direct_spin1 import make_rdm1
    for angle in (.2,.7,1.2):
        ci=np.array([[np.cos(angle),np.sin(angle)]])
        density=make_rdm1(ci,2,(2,1))
        np.testing.assert_allclose(np.linalg.eigvalsh(density),[1.,2.],atol=1e-14)
        restored=restore_single_hole_ci(density)
        np.testing.assert_allclose(make_rdm1(restored,2,(2,1)),density,atol=1e-14)
    with pytest.raises(ValueError,match='not an exact single-hole'):
        restore_single_hole_ci(np.diag([1.5,1.5]))


def test_linear_pi_transport_preserves_pair_metric_and_rigid_geometry():
    from pyscf import gto
    from scipy.spatial.transform import Rotation
    mol=gto.M(atom='O 0 0 0; H 0 0 1',basis='sto-3g',spin=1,verbose=0)
    orbital=np.zeros(mol.nao_nr());orbital[mol.ao_labels().index('0 O 2px   ')]=1
    orbital/=np.sqrt(orbital@mol.intor_symmetric('int1e_ovlp')@orbital)
    coordinates=mol.atom_coords();target=Rotation.from_rotvec([.2,.3,-.4]).apply(coordinates)+np.array([1.,2.,3.])
    fragment,pair=linear_pi_pair(mol,orbital,target)
    np.testing.assert_allclose(pair.T@fragment.intor_symmetric('int1e_ovlp')@pair,np.eye(2),atol=1e-12)
    target[1]+=.1*(target[1]-target[0])
    with pytest.raises(ValueError,match='retain its linear reference geometry'):
        linear_pi_pair(mol,orbital,target)


def test_linear_sigma_transport_retains_one_axial_component():
    from pyscf import gto
    from scipy.spatial.transform import Rotation
    from matrix_pyscf.single_hole_reference import transport_linear_orbital
    mol=gto.M(atom='O 0 0 0; H 0 0 1',basis='sto-3g',spin=1,verbose=0)
    orbital=np.zeros(mol.nao_nr());orbital[mol.ao_labels().index('0 O 2pz   ')]=1
    orbital/=np.sqrt(orbital@mol.intor_symmetric('int1e_ovlp')@orbital)
    rotation=Rotation.from_rotvec([.3,-.2,.4])
    shift=np.array([1.,2.,3.])
    target=rotation.apply(mol.atom_coords())+shift
    fragment,columns=transport_linear_orbital(mol,orbital,target,axial_angles=(0.,np.pi/2))
    np.testing.assert_allclose(columns.T@fragment.intor_symmetric('int1e_ovlp')@columns,
                               np.ones((2,2)),atol=1.e-12)
    points=np.array([[.4,.3,.2],[-.2,.7,1.3],[.5,-.4,-.8]])
    source_values=mol.eval_gto('GTOval_sph',points)@orbital
    target_values=fragment.eval_gto('GTOval_sph',rotation.apply(points)+shift)@columns
    np.testing.assert_allclose(target_values,np.repeat(source_values[:,None],2,axis=1),atol=1.e-12)


def test_reloaded_checkpoint_uses_current_job_stream(monkeypatch):
    import io
    import sys
    from types import SimpleNamespace
    from pyscf import lib
    from matrix_pyscf.reference_replay import _load_checkpoint_molecule
    closed = io.StringIO(); closed.close()
    molecule = SimpleNamespace(stdout=closed)
    monkeypatch.setattr(lib.chkfile, 'load_mol', lambda path: molecule)
    with io.StringIO() as current:
        monkeypatch.setattr(sys, 'stdout', current)
        loaded = _load_checkpoint_molecule('saved.chk')
        print('next geometry', file=loaded.stdout)
        assert current.getvalue() == 'next geometry\n'


@pytest.mark.parametrize('with_symmetry',[False,True])
def test_canonical_response_map_preserves_native_energies_without_reoptimization(with_symmetry):
    from pyscf import gto,scf,mcpdft,fci,lib,symm
    from scipy.linalg import eigh
    from matrix_pyscf.single_hole_reference import canonical_single_orbital_reference
    # Algebraic native-backend identity at fixed orbitals; no SCF optimization.
    mol=gto.M(atom='H 0 0 0; H 0 0 1',basis='sto-3g',charge=-1,spin=1,
              symmetry=with_symmetry,verbose=0)
    mf=scf.ROHF(mol);_,mo=eigh(mf.get_hcore(),mf.get_ovlp());mf.mo_coeff=mo
    mf.mo_occ=np.array([2.,1.]);mf.converged=True
    pair=mcpdft.CASSCF(mf,'tLDA',2,(2,1),grids_level=0);pair.chkfile=None
    if mol.symmetry:
        labels=symm.label_orb_symm(mol,mol.irrep_id,mol.symm_orb,mo)
        mo=lib.tag_array(mo,orbsym=np.asarray(labels))
        pair.fcisolver.orbsym=np.asarray(labels);pair.fcisolver.wfnsym=int(labels[1])
    pair.mo_coeff=mo;pair.ci=np.array([[1.,0.]])
    h1,ecore=pair.get_h1eff(mo);h2=pair.get_h2eff(mo)
    pair.e_mcscf=ecore+fci.direct_spin1.energy(h1,h2,pair.ci,2,(2,1))
    pair.compute_pdft_energy_(dump_chk=False)
    canonical,proof=canonical_single_orbital_reference(pair)
    assert canonical.ncas==1 and tuple(canonical.nelecas)==(1,0)
    assert max(abs(v)for v in proof['energy_differences_hartree'])<1e-10
    assert canonical.chkfile is None


def test_force_qualification_optimizes_pair_and_evaluates_only_canonical_response(monkeypatch):
    from types import SimpleNamespace
    from matrix_pyscf import reference_precision as precision
    from matrix_pyscf import single_hole_reference as owner
    pair=SimpleNamespace(ncas=2,nelecas=(2,1),converged=True,
        mol=SimpleNamespace(atom_coords=lambda:np.zeros((2,3)),spin=1,groupname='C1'))
    canonical=SimpleNamespace(converged=True,ncas=1)
    calls=[]
    def optimize(reference,*args,**kwargs):
        assert reference is pair
        calls.append(reference)
        return dict(converged=True,orbital_gradient_norm=1e-7)
    monkeypatch.setattr(precision,'_optimize_reference',optimize)
    monkeypatch.setattr(owner,'canonical_single_orbital_reference',lambda reference:(canonical,dict(energy_differences_hartree=[0.,0.])))
    monkeypatch.setattr(precision,'_stationarity',lambda reference:1e-7)
    def endpoints(reference):
        assert reference is canonical
        return np.array([-1.,-.9]),np.zeros((2,2,3)),dict(converged=True)
    monkeypatch.setattr(precision,'_endpoint_jets',endpoints)
    _,_,proof=owner.force_qualified_single_hole_endpoints(pair)
    assert len(calls)==2 and proof['qualified']
    precision.verify_reference_force_precision(proof)


def test_saved_electronic_evidence_rejects_root_and_subspace_changes():
    from copy import deepcopy
    from matrix_pyscf.single_hole_reference import verify_single_hole_continuity
    proof=dict(schema='matrix.pyscf.single_hole_continuity.v1',qualified=True,root=0,
        natural_occupations=[1.,2.],native_root_overlap_squared=1.,
        pair_occupied_alpha_overlap_singular_values=[1.,.999],minimum_pair_subspace_overlap=.99,
        fixed_seed=dict(seed_energy_differences_hartree=[1e-13,2e-13],
                        source_active_electrons=[1,0],active_electrons=[2,1]))
    assert verify_single_hole_continuity(proof) is proof
    for key,value in [('root',1),('native_root_overlap_squared',.9),
                      ('pair_occupied_alpha_overlap_singular_values',[1.,.5])]:
        changed=deepcopy(proof);changed[key]=value
        with pytest.raises(ValueError):verify_single_hole_continuity(changed)
    changed=deepcopy(proof);changed['fixed_seed']['seed_energy_differences_hartree']=[1e-4,0.]
    with pytest.raises(ValueError):verify_single_hole_continuity(changed)
