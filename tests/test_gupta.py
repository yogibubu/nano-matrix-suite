"""Small numerical correctness checks, run on the verified compute host."""
from copy import deepcopy
import json
import numpy as np
import pytest
from matrix_architect.gupta import (
    GuptaParameters, AG_CLUSTER_LENGTH_RESCALED, CLERI_ROSATO_AU, attach_gupta_cluster,
    gupta_energy_gradient, gupta_hessian_vector_product,
)
from matrix_zaff.gupta import gupta_filter_vdw_pairs, EV_TO_HARTREE, BOHR_TO_ANGSTROM
from matrix_zaff.seed_runtime import (
    ZaffSeedDynamicsRuntime, evaluate_zaff_seed_energy,
    evaluate_zaff_fast_rigid_torsional_batch_energies, ZAFF_SEED_MODEL_SCHEMA,
    ZAFF_FAST_RIGID_TORSIONAL_ZOOM, _guarded_exppe_derivatives,
)
from matrix_zaff.radial import exppe_from_minimum, mie_minimum_derivatives

X = np.array([[0.,0.,0.], [2.8,.1,0.], [.2,2.7,.3], [.2,.4,2.6]])


@pytest.mark.parametrize('p',[AG_CLUSTER_LENGTH_RESCALED,CLERI_ROSATO_AU])
def test_analytic_gradient_hvp_and_invariances(p):
    e,g=gupta_energy_gradient(X,p)
    h=1e-5
    numeric=np.zeros_like(X)
    for i in range(X.size):
        d=np.zeros(X.size);d[i]=h;d=d.reshape(X.shape)
        numeric.ravel()[i]=(gupta_energy_gradient(X+d,p)[0]-gupta_energy_gradient(X-d,p)[0])/(2*h)
    np.testing.assert_allclose(g,numeric,atol=2e-8)
    v=np.random.default_rng(42).normal(size=X.shape)
    hv=gupta_hessian_vector_product(X,v,p)
    np.testing.assert_allclose(hv,(gupta_energy_gradient(X+h*v,p)[1]-gupta_energy_gradient(X-h*v,p)[1])/(2*h),atol=2e-7)
    np.testing.assert_allclose(g.sum(0),0.,atol=1e-13)
    np.testing.assert_allclose(np.cross(X,g).sum(0),0.,atol=1e-12)
    np.testing.assert_allclose(gupta_energy_gradient(X+12,p)[0],e,atol=1e-13)
    permutation=[3,0,2,1]
    np.testing.assert_allclose(gupta_energy_gradient(X[permutation],p)[1],g[permutation])
    np.testing.assert_allclose(gupta_hessian_vector_product(X,np.ones_like(X),p),0.,atol=1e-13)


@pytest.mark.parametrize('p',[AG_CLUSTER_LENGTH_RESCALED,CLERI_ROSATO_AU])
def test_dimer_counting_isolation_and_validation(p):
    e,_=gupta_energy_gradient([[0,0,0],[p.r0,0,0]],p)
    assert e==pytest.approx(2*(p.A-p.xi))
    e,g=gupta_energy_gradient([[0,0,0]],p)
    assert e==0.;np.testing.assert_array_equal(g,np.zeros((1,3)))
    assert gupta_energy_gradient([[0,0,0],[1e5,0,0]],p)[0]==0.
    for values in [(-1,1,10,3,2.9),(.1,1,2,3,2.9),(.1,1,10,3,float('nan'))]:
        with pytest.raises(ValueError):GuptaParameters(*values)
    with pytest.raises(ValueError,match='coincide'):gupta_energy_gradient(np.zeros((2,3)))


def model():
    return dict(schema=ZAFF_SEED_MODEL_SCHEMA,atoms=['Ag','Ag','C'],bonds=[],angles=[],torsions=[],
      charge_response={'default_model':'frozen_gaussian'},
      nonbonded=dict(short_range_cutoff_angstrom=12.,neighbor_list_minimum_atoms=64,fmm_minimum_atoms=256,fmm_precision=1e-10),
      nonbonded_atoms=[dict(atom=i,atomic_charge=q,epsilon_hartree=.0001,rmin_half_angstrom=1.5)
                       for i,q in enumerate([.1,-.1,0.])])


def test_attachment_partition_roundtrip_and_rejections():
    original=model();pristine=deepcopy(original)
    m=attach_gupta_cluster(original,[0,1],element='Ag',parameters=AG_CLUSTER_LENGTH_RESCALED)
    assert original==pristine
    assert json.loads(json.dumps(m))==m
    assert gupta_filter_vdw_pairs(m,[(0,1),(0,2),(1,2)]).tolist()==[[0,2],[1,2]]
    for indices in ([0,0],[0,9],[0,2],[],[.5,1]):
        with pytest.raises(ValueError):attach_gupta_cluster(original,indices,element='Ag',parameters=AG_CLUSTER_LENGTH_RESCALED)
    with pytest.raises(ValueError,match='overlap'):
        attach_gupta_cluster(m,[0],element='Ag',parameters=AG_CLUSTER_LENGTH_RESCALED)
    original['bonds']=[dict(atoms=[0,1])]
    with pytest.raises(ValueError,match='bonded'):attach_gupta_cluster(original,[0,1],element='Ag',parameters=AG_CLUSTER_LENGTH_RESCALED)


@pytest.mark.parametrize('zoom',[None,ZAFF_FAST_RIGID_TORSIONAL_ZOOM])
def test_seed_energy_gradient_hvp_hessian_batch_partition(zoom):
    m=model()
    mixed=attach_gupta_cluster(m,[0,1],element='Ag',parameters=AG_CLUSTER_LENGTH_RESCALED)
    xyz=np.array([[0.,0.,0.],[2.8,.2,0.],[1.,.2,3.8]])
    runtime=ZaffSeedDynamicsRuntime(mixed,zoom_level=zoom)
    result=runtime.energy_gradient_hessian(xyz)
    plain=evaluate_zaff_seed_energy(m,xyz,zoom_level=zoom)[0]
    radial=exppe_from_minimum(mie_minimum_derivatives(.0001,3.,12.,6.))
    internal=_guarded_exppe_derivatives(radial,float(np.linalg.norm(xyz[0]-xyz[1])),3.)[0]
    expected=plain-internal+gupta_energy_gradient(xyz[:2],AG_CLUSTER_LENGTH_RESCALED)[0]*EV_TO_HARTREE
    assert result.energy_hartree==pytest.approx(expected,abs=1e-12)
    assert evaluate_zaff_seed_energy(mixed,xyz,zoom_level=zoom)[0]==pytest.approx(expected,abs=1e-12)
    assert result.execution['gupta_cluster_count']==1
    assert 'gupta_quadratic_small_cluster' in result.execution['linear_scaling_blockers']
    assert not result.execution['linear_scaling_certified']
    v=np.random.default_rng(2).normal(size=xyz.shape)
    h=1e-5
    numeric=(runtime.evaluate(xyz+h*BOHR_TO_ANGSTROM*v).gradient_hartree_per_bohr-runtime.evaluate(xyz-h*BOHR_TO_ANGSTROM*v).gradient_hartree_per_bohr)/(2*h)
    hv=runtime.hessian_vector_product(xyz,v)
    np.testing.assert_allclose(hv.ravel(),numeric.ravel(),atol=2e-8)
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2@v.ravel(),hv.ravel(),atol=2e-10)
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2,result.hessian_hartree_per_bohr2.T,atol=2e-10)
    # Check every Cartesian energy derivative, including the metal-ligand pairs.
    for i in range(xyz.size):
        d=np.zeros(xyz.size);d[i]=h*BOHR_TO_ANGSTROM;d=d.reshape(xyz.shape)
        derivative=(evaluate_zaff_seed_energy(mixed,xyz+d,zoom_level=zoom)[0]-evaluate_zaff_seed_energy(mixed,xyz-d,zoom_level=zoom)[0])/(2*h)
        assert derivative==pytest.approx(result.gradient_hartree_per_bohr.ravel()[i],abs=2e-8)
    if zoom:
        batch=evaluate_zaff_fast_rigid_torsional_batch_energies(mixed,np.array([xyz,xyz+.2]))
        np.testing.assert_allclose(batch,[expected,expected],atol=1e-12)
