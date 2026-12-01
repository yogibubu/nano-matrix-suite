"""Local torsions are geometric constraints before any normal-mode solve."""
from dataclasses import replace
import numpy as np
import pytest
from matrix_smith.models import GICDefinition,GICPrimitive,FrozenGIC
from matrix_smith import build_local_torsion_section
from matrix_smith.evaluation import build_gic_b_matrix
from matrix_gf import conditional_internal_modes,conditional_metric_jet


def chain(count=4):
    x=np.array([[0.,0.,0.],[1.4,0.,0.],[2.,1.2,0.],[3.1,1.6,.9],[3.9,.8,1.4]])[:count]
    primitives=[]
    for function,size,family in [('R',2,'STRETCH'),('A',3,'BEND'),('D',4,'TORSION')]:
        for i in range(count-size+1):
            primitives.append(GICPrimitive(f'p{len(primitives)}','local',family,function,tuple(range(i+1,i+1+size))))
    gics=tuple(FrozenGIC(f'q{i}','local',p.family,'',p.identifier,'NONE',((p.identifier,1.),)) for i,p in enumerate(primitives))
    n=3*count-6
    d=GICDefinition('test','C1',False,n,n,len(primitives),tuple(map(tuple,x)),tuple(primitives),gics)
    return x,np.arange(count)+1.,d


@pytest.mark.parametrize('count',[4,5])
def test_finite_sam_displacements_hold_all_local_torsions(tmp_path,count):
    x,m,d=chain(count);s=build_local_torsion_section(d,x,m);geometry=s.realization(tmp_path)
    assert len(s.torsion_indices)==count-3
    q=np.zeros(d.rank);q[list(s.sam_indices)]=np.random.default_rng(75).normal(size=len(s.sam_indices))*.015
    y,a,b=geometry(q)
    np.testing.assert_allclose(s.torsion_displacement(y),0.,atol=4e-12)
    bp=np.asarray(build_gic_b_matrix(s.definition,coordinates_angstrom=y).rows)
    np.testing.assert_allclose(bp[list(s.torsion_indices)]@a[:,list(s.sam_indices)],0,atol=2e-12)
    np.testing.assert_allclose(bp@a,np.eye(d.rank),atol=3e-12)


def test_reaction_is_additional_fixed_coordinate(tmp_path):
    x,m,d=chain(5);cov=np.asarray(build_gic_b_matrix(d,coordinates_angstrom=x).rows)[[0]]
    s=build_local_torsion_section(d,x,m,fixed_cartesian_covectors=cov)
    assert len(s.fixed_indices)==1 and len(s.torsion_indices)==2 and len(s.sam_indices)==6
    q=np.zeros(d.rank);q[list(s.sam_indices)]=.01
    y,a,b=s.realization(tmp_path)(q)
    np.testing.assert_allclose(s.torsion_displacement(y),0.,atol=3e-12)
    assert abs(np.linalg.norm(y[0]-y[1])-np.linalg.norm(x[0]-x[1]))<3e-12


def test_conditional_modes_live_in_fixed_torsion_section(tmp_path):
    x,m,d=chain();s=build_local_torsion_section(d,x,m);_,a,b=s.realization(tmp_path)(np.zeros(d.rank))
    modes=conditional_internal_modes(np.zeros(x.size),np.eye(x.size)*.1,a,b,m,s.sam_indices)
    phi=np.asarray(build_gic_b_matrix(s.definition,coordinates_angstrom=x).rows)[list(s.torsion_indices)]
    np.testing.assert_allclose(phi@modes.cartesian_displacements_angstrom,0.,atol=2e-12)
    np.testing.assert_allclose(modes.mass_weighted_modes.T@modes.mass_weighted_modes,np.eye(5),atol=2e-12)
    assert len(modes.frequencies_cm)==5 and np.all(modes.frequencies_cm>0)
    y,_,_=modes.realization(s.realization(tmp_path/'conditional'))(np.full(5,.01))
    np.testing.assert_allclose(s.torsion_displacement(y),0.,atol=3e-12)


@pytest.mark.parametrize('count',[4,5])
def test_local_rotors_are_mass_dual_and_sam_is_kinetically_orthogonal(tmp_path,count):
    from matrix_smith.eckart_chart import eckart_rigid_constraint_rows
    x,m,d=chain(count);s=build_local_torsion_section(d,x,m)
    mass=np.repeat(m,3);rigid=eckart_rigid_constraint_rows(x,m)
    t=np.column_stack([s.rotor_velocity(x,i) for i in range(len(s.torsion_indices))])
    mr=rigid.T/mass[:,None]
    t-=mr@np.linalg.solve(rigid@mr,rigid@t)
    bp=np.asarray(build_gic_b_matrix(s.definition,coordinates_angstrom=x).rows)
    np.testing.assert_allclose(bp[list(s.torsion_indices)]@t,np.eye(len(s.torsion_indices)),atol=3e-12)
    _,a,_=s.realization(tmp_path)(np.zeros(d.rank))
    np.testing.assert_allclose(t.T@(mass[:,None]*a[:,list(s.sam_indices)]),0.,atol=3e-12)


def test_rotation_covariance_and_local_not_normal_mode_selection(tmp_path):
    x,m,d=chain();s=build_local_torsion_section(d,x,m)
    from scipy.spatial.transform import Rotation
    r=Rotation.from_rotvec([.3,.2,-.1]).as_matrix();y=x@r+1.5
    t=build_local_torsion_section(d,y,m)
    assert s.central_bonds==t.central_bonds
    b1=np.asarray(build_gic_b_matrix(s.definition,coordinates_angstrom=x).rows)[0]
    b2=np.asarray(build_gic_b_matrix(t.definition,coordinates_angstrom=y).rows)[0]
    np.testing.assert_allclose(b2.reshape(-1,3),b1.reshape(-1,3)@r,atol=3e-12)


def test_dependent_reaction_and_torsion_is_rejected():
    x,m,d=chain();section=build_local_torsion_section(d,x,m)
    b=np.asarray(build_gic_b_matrix(section.definition,coordinates_angstrom=x).rows)
    with pytest.raises(ValueError,match='dependent'):
        build_local_torsion_section(d,x,m,fixed_cartesian_covectors=b[list(section.torsion_indices)])


def test_shared_metric_jet_constant_geometry():
    a=np.array([[1.,.2],[0.,2.],[.4,.1]])
    g,g1,g2,scalar=conditional_metric_jet(lambda q:a,[2.],2)
    from matrix_chem import BOHR_TO_ANGSTROM
    np.testing.assert_allclose(g,np.linalg.inv(a.T@(2*a))*BOHR_TO_ANGSTROM**2)
    np.testing.assert_allclose(g1,0.);np.testing.assert_allclose(g2,0.);assert scalar==0.


def test_local_section_is_atom_permutation_covariant(tmp_path):
    x,m,d=chain();permutation=np.array([3,1,0,2]);inverse=np.argsort(permutation)
    mapping={int(old)+1:int(new)+1 for new,old in enumerate(permutation)}
    other=replace(d,primitives=tuple(replace(p,atoms=tuple(mapping[i] for i in p.atoms)) for p in d.primitives))
    s=build_local_torsion_section(d,x,m)
    t=build_local_torsion_section(other,x[permutation],m[permutation])
    a=s.realization(tmp_path/'first')(np.zeros(d.rank))[1][:,list(s.sam_indices)]
    b=t.realization(tmp_path/'second')(np.zeros(d.rank))[1][:,list(t.sam_indices)]
    b=b.reshape(4,3,-1)[inverse].reshape(12,-1)
    qa=np.linalg.qr(np.repeat(np.sqrt(m),3)[:,None]*a)[0]
    qb=np.linalg.qr(np.repeat(np.sqrt(m),3)[:,None]*b)[0]
    np.testing.assert_allclose(qa@qa.T,qb@qb.T,atol=3e-12)


def test_shared_curvilinear_metric_and_ordered_scalar():
    alpha=.1;mass=2.
    jac=lambda q:np.array([[1+alpha*q[0]],[0.],[0.]])
    g,g1,g2,scalar=conditional_metric_jet(jac,[mass],1,step=.001)
    from matrix_chem import BOHR_TO_ANGSTROM
    from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM,CM_PER_HARTREE
    unit=BOHR_TO_ANGSTROM**2
    np.testing.assert_allclose(g,[[unit/mass]],rtol=1e-12)
    np.testing.assert_allclose(g1,[[[-2*alpha*unit/mass]]],rtol=1e-7)
    np.testing.assert_allclose(g2,[[[[6*alpha*alpha*unit/mass]]]],rtol=2e-7)
    scale=HESSIAN_EIGENVALUE_TO_CM**2*unit/CM_PER_HARTREE
    np.testing.assert_allclose(scalar,-5/8*scale*alpha*alpha/mass,rtol=2e-7)


def test_exact_local_phase_kernel_derivatives():
    x,m,d=chain(5);s=build_local_torsion_section(d,x,m);kernel=s.displacement_kernel()
    value,j,h=kernel.value(x)
    np.testing.assert_allclose(value,0.,atol=1e-14)
    direction=np.random.default_rng(55).normal(size=x.shape);direction/=np.linalg.norm(direction)
    step=1e-5
    plus,jp,_=kernel.value(x+step*direction)
    minus,jm,_=kernel.value(x-step*direction)
    np.testing.assert_allclose((plus-minus)/(2*step),direction.ravel()@j,atol=2e-10)
    np.testing.assert_allclose((jp-jm)/(2*step),np.einsum('ijk,j->ik',h,direction.ravel()),atol=2e-9)


def test_conditional_modes_include_nonstationary_curvature_and_keep_sign():
    from matrix_chem import BOHR_TO_ANGSTROM
    from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
    a=np.array([[1.,0.],[0.,1.],[0.,0.]])
    second=np.zeros((3,2,2));second[0,0,0]=2.
    modes=conditional_internal_modes(np.array([-1.,0.,0.]),np.eye(3),a,second,[2.],[0,1])
    np.testing.assert_allclose(modes.force_constants_hartree,np.diag([-1.,1.]))
    np.testing.assert_allclose(modes.frequencies_cm,
        np.array([-1.,1.])*HESSIAN_EIGENVALUE_TO_CM*BOHR_TO_ANGSTROM/np.sqrt(2.))


def test_conditional_field_preserves_mixed_cubics_and_paired_quartics():
    from matrix_gf.local_lam import acquire_conditional_internal_field
    from itertools import permutations
    f=np.diag([.3,.5]);c=np.zeros((2,)*3);q=np.zeros((2,)*4)
    for indices in set(permutations((0,0,1))):c[indices]=.12
    for indices in set(permutations((0,0,1,1))):q[indices]=.08
    def geometry(z):
        return np.r_[z,0.].reshape(1,3),np.eye(3)[:,:2],np.zeros((3,2,2))
    def jet(x):
        z=x.ravel()[:2]
        e=z@f@z/2+np.einsum('ijk,i,j,k',c,z,z,z)/6+np.einsum('ijkl,i,j,k,l',q,z,z,z,z)/24
        g=f@z+np.einsum('ijk,j,k->i',c,z,z)/2+np.einsum('ijkl,j,k,l->i',q,z,z,z)/6
        h=f+np.einsum('ijk,k->ij',c,z)+np.einsum('ijkl,k,l->ij',q,z,z)/2
        return e,np.r_[g,0.],np.pad(h,((0,1),(0,1)))
    field=acquire_conditional_internal_field(jet,geometry,2,[1.])
    for key,expected in [('hessian',f),('cubic',c),('quartic',q)]:
        np.testing.assert_allclose(field[key],expected,atol=3e-12)
