"""Derivative identifiability, symmetry costs, and variation-driven coverage."""
from itertools import permutations
import numpy as np
import pytest
from matrix_gf.tiered_anharmonic import (acquire_tiered_anharmonic,complete_tiered_from_reference,
                                         classify_transverse_variation)


def tensor(n,order,entries):
    out=np.zeros((n,)*order)
    for key,value in entries.items():
        for p in set(permutations(key)):out[p]=value
    return out


def polynomial(C,Q):
    n=len(C);H=np.diag([-2.]+[3.+i for i in range(n-1)]);g=np.arange(n)*.03
    def energy(x):return 5+g@x+x@H@x/2+np.einsum('ijk,i,j,k',C,x,x,x)/6+np.einsum('ijkl,i,j,k,l',Q,x,x,x,x)/24
    def gradient(x):return g+H@x+np.einsum('ijk,j,k->i',C,x,x)/2+np.einsum('ijkl,j,k,l->i',Q,x,x,x)/6
    def hessian(x):return H+np.einsum('ijk,k->ij',C,x)+np.einsum('ijkl,k,l->ij',Q,x,x)/2
    return energy,gradient,hessian


@pytest.mark.parametrize('unequal',[False,True])
def test_three_hessians_and_gradient_tier_have_exact_declared_coverage(unequal):
    n=4;C=tensor(n,3,{(0,1,2):2.,(1,1,2):3.,(1,2,3):4.,(2,2,2):5.})
    Q=tensor(n,4,{(0,0,1,2):6.,(2,2,2,2):7.,(1,1,2,2):8.,(1,2,3,3):9.})
    steps=np.tile([.06,.08],(n,1)) if unequal else .06
    result=acquire_tiered_anharmonic(*polynomial(C,Q),np.zeros(n),reaction_mode=0,intermediate_modes=[2],steps=steps)
    for name,expected in [('cubic',C),('quartic',Q)]:
        mask=result[name+'_observed'];np.testing.assert_allclose(result[name][mask],expected[mask],atol=2e-8)
        assert np.all(np.isnan(result[name][~mask]))
    assert result['cubic_observed'][0,1,2]
    assert result['quartic_observed'][0,0,1,2]
    assert result['cubic_observed'][1,2,2]
    assert not result['cubic_observed'][1,2,3]
    assert not result['quartic_observed'][1,1,2,2]
    assert result['electronic_jobs']==dict(hessian=3,gradient=2,separate_energy=0)
    c,q=complete_tiered_from_reference(result,C,Q)
    np.testing.assert_allclose(c,C,atol=2e-8);np.testing.assert_allclose(q,Q,atol=2e-8)


def test_primary_hessian_acquires_three_distinct_cubic_and_semidiagonal_quartic():
    C=tensor(4,3,{(1,2,3):4.});Q=tensor(4,4,{(1,1,2,2):8.})
    result=acquire_tiered_anharmonic(*polynomial(C,Q),np.zeros(4),reaction_mode=0,primary_modes=[1])
    assert result['cubic'][1,2,3]==pytest.approx(4.)
    assert result['quartic'][1,1,2,2]==pytest.approx(8.)
    assert result['electronic_jobs']['hessian']==5


def test_symmetry_reconstructs_hessian_with_operator_not_equality_of_steps():
    C=tensor(3,3,{(0,2,2):4.});Q=tensor(3,4,{(1,1,2,2):8.})
    e,g,h=polynomial(C,Q)
    # Remove the odd reference gradient so q2 -> -q2 is a true symmetry.
    gg=lambda x:g(x)-np.array([0.,0.,.06])
    ee=lambda x:e(x)-.06*x[2]
    S=np.diag([1.,1.,-1.])
    plain=acquire_tiered_anharmonic(ee,gg,h,np.zeros(3),reaction_mode=0,primary_modes=[2])
    reduced=acquire_tiered_anharmonic(ee,gg,h,np.zeros(3),reaction_mode=0,primary_modes=[2],reflection_actions={2:S})
    assert plain['electronic_jobs']['hessian']==5 and reduced['electronic_jobs']['hessian']==4
    np.testing.assert_allclose(plain['cubic'],reduced['cubic'],equal_nan=True)
    np.testing.assert_allclose(plain['quartic'],reduced['quartic'],equal_nan=True)
    with pytest.raises(ValueError,match='reflection'):
        acquire_tiered_anharmonic(ee,gg,h,np.zeros(3),reaction_mode=0,primary_modes=[2],reflection_actions={2:np.eye(3)})


def test_large_constant_terms_remain_secondary_and_small_varying_terms_are_selected():
    C=tensor(5,3,{(1,2,3):1e4});Q=tensor(5,4,{(1,1,3,3):1e4})
    changed=C+tensor(5,3,{(2,2,4):1.})
    plan=classify_transverse_variation(C,Q,[(changed,Q)],reaction_mode=0,
        cubic_absolute_tolerance=.2,quartic_absolute_tolerance=.2,relative_tolerance=.1)
    assert plan['primary_modes']==[] and plan['intermediate_modes']==[2]
    assert 1 in plan['secondary_modes'] and 3 in plan['secondary_modes']


def test_varying_three_distinct_cubic_requires_one_covering_primary_axis():
    C=np.zeros((5,)*3);Q=np.zeros((5,)*4);sample=tensor(5,3,{(1,2,3):2.})
    plan=classify_transverse_variation(C,Q,[(sample,Q)],reaction_mode=0,
        cubic_absolute_tolerance=.2,quartic_absolute_tolerance=.2)
    assert len(plan['primary_modes'])==1 and plan['primary_modes'][0] in [1,2,3]


def test_invalid_overlap_of_acquisition_classes_is_rejected():
    C=np.zeros((3,)*3);Q=np.zeros((3,)*4)
    with pytest.raises(ValueError,match='disjoint'):
        acquire_tiered_anharmonic(*polynomial(C,Q),np.zeros(3),reaction_mode=0,primary_modes=[1],intermediate_modes=[1])


def test_reactive_three_hessians_cannot_certify_constancy_of_transverse_three_index_cubic():
    C=np.zeros((4,)*3);Q=tensor(4,4,{(0,1,2,3):8.})
    altered=polynomial(C,Q);plain=polynomial(C,np.zeros_like(Q))
    baseline=[acquire_tiered_anharmonic(*model,np.zeros(4),reaction_mode=0) for model in [plain,altered]]
    np.testing.assert_allclose(baseline[0]['cubic'],baseline[1]['cubic'],equal_nan=True)
    np.testing.assert_allclose(baseline[0]['quartic'],baseline[1]['quartic'],equal_nan=True)
    point=np.array([.3,0.,0.,0.])
    hessian_tier=acquire_tiered_anharmonic(*altered,point,reaction_mode=0,primary_modes=[1])
    gradient_tier=acquire_tiered_anharmonic(*altered,point,reaction_mode=0,intermediate_modes=[1,2,3])
    assert hessian_tier['cubic'][1,2,3]==pytest.approx(2.4)
    assert np.isnan(gradient_tier['cubic'][1,2,3])


def test_energy_only_semidiagonal_stencil_exact_coverage_and_shared_cost():
    from matrix_gf.tiered_anharmonic import acquire_energy_semidiagonal_quartics
    C=tensor(4,3,{(1,2,3):7.,(1,1,2):3.})
    Q=tensor(4,4,{(1,1,2,2):8.,(1,1,3,3):-4.,(1,2,3,3):9.,(2,2,2,2):6.})
    e,g,h=polynomial(C,Q)
    result=acquire_energy_semidiagonal_quartics(e,np.array([.1,.2,-.3,.1]),[(1,2),(1,3),(2,1)],steps=[.08,.1,.12,.14])
    assert result['energy_evaluations']==15 # origin + six axes + eight corners
    mask=result['quartic_observed']
    np.testing.assert_allclose(result['quartic'][mask],Q[mask],atol=3e-9)
    assert np.isnan(result['quartic'][1,2,3,3])


def test_energy_only_semidiagonal_refinement_removes_sixth_order_bias():
    from matrix_gf.tiered_anharmonic import acquire_energy_semidiagonal_quartics
    e=lambda x:2*x[0]**2*x[1]**2+3*x[0]**4*x[1]**2+5*x[0]**2*x[1]**4
    def estimate(h):return acquire_energy_semidiagonal_quartics(e,np.zeros(2),[(0,1)],steps=h)['quartic'][0,0,1,1]
    a,b=estimate(.1),estimate(.2)
    assert abs(a-8)<abs(b-8)
    assert (4*a-b)/3==pytest.approx(8.,abs=1e-12)
    with pytest.raises(ValueError):acquire_energy_semidiagonal_quartics(e,np.zeros(2),[(0,0)])


@pytest.mark.parametrize('steps',[.08,np.tile([.07,.1],(3,1))])
def test_secondary_gradient_recovers_three_one_quartics_but_not_pair_pair(steps):
    C=tensor(3,3,{(1,1,2):4.})
    Q=tensor(3,4,{(1,1,1,2):7.2,(1,1,2,2):5.,(1,1,1,1):3.})
    result=acquire_tiered_anharmonic(*polynomial(C,Q),np.zeros(3),reaction_mode=0,auxiliary_modes=[1],steps=steps)
    assert result['quartic'][1,1,1,2]==pytest.approx(7.2,abs=1e-8)
    assert result['quartic'][1,1,1,1]==pytest.approx(3.,abs=1e-8)
    assert np.isnan(result['quartic'][1,1,2,2])
    with pytest.raises(ValueError,match='alias'):
        acquire_tiered_anharmonic(*polynomial(C,Q),np.zeros(3),reaction_mode=0,secondary_modes=[1],intermediate_modes=[2])


def test_observable_classifier_distinguishes_primary_auxiliary_and_harmonic_spectator():
    from matrix_gf import classify_anharmonic_modes,transverse_tier_model
    C=tensor(7,3,{(1,2,3):10.});Q=tensor(7,4,{(4,4,4,4):2.,(5,5,5,5):1e-4})
    evaluate=lambda index,c,q,tiers:np.array([c[1,2,3],q[4,4,4,4],q[5,5,5,5]])
    # Large constant three-index terms still need a primary, despite zero IRC variation.
    plan=classify_anharmonic_modes([(C,Q),(C,Q)],evaluate,reaction_mode=0,absolute_tolerance=.01)
    assert len(plan['primary_modes'])==1 and plan['primary_modes'][0] in [1,2,3]
    assert set(plan['auxiliary_modes'])==({1,2,3,4}-set(plan['primary_modes']))
    assert plan['spectator_modes']==[5,6]
    c,q=transverse_tier_model(C,Q,reaction_mode=0,primary_modes=plan['primary_modes'],auxiliary_modes=plan['auxiliary_modes'])
    assert c[1,2,3]==10 and q[4,4,4,4]==2 and q[5,5,5,5]==0
    assert plan['maximum_normalized_error']<=1


def test_reduction_error_is_global_not_accumulated_per_mode():
    from matrix_gf import classify_anharmonic_modes
    C=np.zeros((5,)*3);Q=tensor(5,4,{(i,i,i,i):.006 for i in range(1,5)})
    evaluate=lambda index,c,q,tiers:sum(q[i,i,i,i] for i in range(1,5))
    plan=classify_anharmonic_modes([(C,Q)],evaluate,reaction_mode=0,absolute_tolerance=.01)
    assert len(plan['spectator_modes'])==1
    assert plan['maximum_normalized_error']==pytest.approx(.6)


def test_spectator_harmonic_model_preserves_irc_dependent_quadratic_bath():
    from matrix_gf import transverse_tier_model
    C=tensor(3,3,{(0,2,2):4.,(1,2,2):5.})
    Q=tensor(3,4,{(0,0,2,2):6.,(0,2,2,2):7.,(2,2,2,2):8.})
    c,q=transverse_tier_model(C,Q,reaction_mode=0,primary_modes=[1],auxiliary_modes=[])
    assert c[0,2,2]==4 and q[0,0,2,2]==6
    assert c[1,2,2]==0 and q[0,2,2,2]==0 and q[2,2,2,2]==0


def test_unsupported_four_distinct_quartics_prevent_false_certification():
    from matrix_gf import classify_anharmonic_modes
    C=np.zeros((5,)*3);Q=tensor(5,4,{(1,2,3,4):10.})
    with pytest.raises(ValueError,match='unsupported'):
        classify_anharmonic_modes([(C,Q)],lambda i,c,q,tiers:q[1,2,3,4],reaction_mode=0,absolute_tolerance=.1)


def test_kinetic_anharmonicity_alone_can_prevent_harmonic_spectator():
    from matrix_gf import classify_anharmonic_modes
    C=np.zeros((3,)*3);Q=np.zeros((3,)*4)
    def evaluate(index,c,q,tiers):
        # Represents a known kinetic correction; potential tensors are zero.
        return 10. if tiers is None or 1 not in tiers['spectator_modes'] else 0.
    plan=classify_anharmonic_modes([(C,Q)],evaluate,reaction_mode=0,absolute_tolerance=.1)
    assert plan['primary_modes']==[] and plan['auxiliary_modes']==[1]
    assert plan['spectator_modes']==[2]


def test_path_control_can_require_primary_absent_at_the_ts():
    from matrix_gf import classify_anharmonic_modes
    C=np.zeros((4,)*3);Q=np.zeros((4,)*4)
    path_C=tensor(4,3,{(1,2,3):2.})
    evaluate=lambda index,c,q,tiers:c[1,2,3]
    plan=classify_anharmonic_modes([(C,Q),(path_C,Q)],evaluate,reaction_mode=0,absolute_tolerance=.1)
    assert len(plan['primary_modes'])==1
    assert plan['spectator_modes']==[]
    assert plan['independent_holdout_required']


def test_failed_resonant_trial_cannot_be_accepted_as_a_reduction():
    from matrix_gf import classify_anharmonic_modes
    C=np.zeros((2,)*3);Q=np.zeros((2,)*4)
    def evaluate(index,c,q,tiers):
        if tiers is not None and not tiers['primary_modes']:
            raise ValueError('trial resonant block is unqualified')
        return 0.
    plan=classify_anharmonic_modes([(C,Q)],evaluate,reaction_mode=0,absolute_tolerance=.1)
    assert plan['primary_modes']==[1]
