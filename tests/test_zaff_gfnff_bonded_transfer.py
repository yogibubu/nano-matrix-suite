"""General element/context transfer, radial conversion and angular K2."""
import math
import pytest
from matrix_zaff.gfnff_bonded_parameters import (
    BOHR, bonded_bond_parameters, bonded_angle_parameters, _payload,
)
from matrix_zaff.radial import inverse_power_stretch_from_morse_prior


@pytest.mark.parametrize('z',range(1,104))
def test_all_source_elements_and_coordination(z):
    for cn in (1,2,3,4,6,8,9,12):
        p=bonded_bond_parameters(z,8,cn,2,charge_i=.7,charge_j=-.35)
        reverse=bonded_bond_parameters(8,z,2,cn,charge_i=-.35,charge_j=.7)
        assert p["transfer"]==reverse["transfer"]
        for key in p.keys()-{"transfer"}: assert p[key]==pytest.approx(reverse[key],rel=2.e-15)
        assert p['d_e_hartree']>0 and p['r0_angstrom']>0
        assert p['transfer']['electrostatics_12_13']=='RETAINED_GAUSSIAN'
        assert p['transfer']['qualification']=='SOURCE_TRANSFER_NOT_QM_QUALIFIED'


@pytest.mark.parametrize('z',[6,26,57,64,71,79,89,103])
def test_radial_conversion_preserves_source_depth_and_curvature(z):
    p=bonded_bond_parameters(z,9,8,1,charge_i=.8,charge_j=-.2)
    v=inverse_power_stretch_from_morse_prior(p['d_e_hartree'],p['r0_angstrom'],p['alpha_per_angstrom'])
    r=p['r0_angstrom'];h=1.e-4
    assert v.derivatives(r).energy==pytest.approx(0.,abs=1.e-25)
    # Independent Gaussian local curvature and source bohr -> angstrom conversion.
    k=2*p['d_e_hartree']*p['gfnff_gaussian_exponent_per_bohr2']/BOHR**2
    fd=(v.derivatives(r+h).energy+v.derivatives(r-h).energy-2*v.derivatives(r).energy)/h**2
    assert fd==pytest.approx(k,rel=2.e-6)
    assert v.depth==p['d_e_hartree']


@pytest.mark.parametrize('z',[57,64,71])
@pytest.mark.parametrize('cn',[2,3,4,5,6,8,9,12])
def test_general_lanthanide_angles(z,cn):
    p=bonded_angle_parameters(8,z,17,cn,theta0_radian=2.,observed_angle_radian=1.5,charges=(-.3,.8,-.4))
    theta=p['theta0_radian'];k=p['k_hartree_per_radian2'];a=p['gfnff_angular_amplitude_hartree']
    assert k>0 and math.isfinite(k)
    assert theta==pytest.approx({2:math.pi,3:2*math.pi/3,4:math.acos(-1/3)}.get(cn,math.pi/2))
    h=1.e-5
    # Independent source angle shape and local second derivative.
    if cn==2:
        energy=lambda t:a*(t-theta)**2
    else:
        energy=lambda t:a*(math.cos(t)-math.cos(theta))**2
    assert (energy(theta+h)+energy(theta-h))/h**2==pytest.approx(2*k,rel=1.e-8)
    linear=bonded_angle_parameters(8,z,17,cn,theta0_radian=2.,observed_angle_radian=math.pi)
    assert linear['theta0_radian']==math.pi


def test_ligand_specific_angular_coefficients_and_cm5_effect():
    a=bonded_angle_parameters(8,64,8,8,theta0_radian=1.5,observed_angle_radian=1.5)
    b=bonded_angle_parameters(17,64,17,8,theta0_radian=1.5,observed_angle_radian=1.5)
    c=bonded_angle_parameters(8,64,8,8,theta0_radian=1.5,observed_angle_radian=1.5,charges=(-.4,.8,-.4))
    assert a['k_hartree_per_radian2']!=b['k_hartree_per_radian2']
    assert c['k_hartree_per_radian2']==a['k_hartree_per_radian2']
    assert c['transfer']['bonded_polarity_correction']=='NEUTRAL_WITH_CM5'
    d=bonded_angle_parameters(8,64,8,8,theta0_radian=1.5,observed_angle_radian=1.5,
        charges=(-.1,.2,-.1),charge_model='GFNFF_TOPOLOGICAL_EEQ')
    assert d['k_hartree_per_radian2']!=a['k_hartree_per_radian2']


@pytest.mark.parametrize('value',[0,104,57.5,True,float('nan')])
def test_invalid_elements(value):
    with pytest.raises((ValueError,OverflowError)):bonded_bond_parameters(value,8,8,2)


@pytest.mark.parametrize('value',[-1,float('nan'),float('inf')])
def test_invalid_context(value):
    with pytest.raises(ValueError):bonded_bond_parameters(64,8,value,2)
    with pytest.raises(ValueError):bonded_bond_parameters(64,8,8,2,charge_i=value if value!=-1 else float('nan'))


@pytest.mark.parametrize('cn',[2,3,4,6,8,9,12])
def test_compiled_lanthanide_multicoordination_cartesian_derivatives(cn):
    import json
    import numpy as np
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime
    xyz=np.zeros((cn+1,3))
    # Fixed geometric design, independent of the transferred energy.
    for i in range(cn):
        z=1.-2.*(i+.5)/cn;t=i*math.pi*(3.-math.sqrt(5.))
        xyz[i+1]=2.3*np.array((math.sqrt(1-z*z)*math.cos(t),math.sqrt(1-z*z)*math.sin(t),z))
    charges=[.8]+[-.8/cn]*cn
    model=compile_zaff_seed_model(['Gd']+['F']*cn,xyz,cm5_charges=charges,
        mayer_bond_orders={(0,i):.7 for i in range(1,cn+1)},
        periodic_bond_prior="gfnff680", periodic_angle_prior="gfnff680")
    assert len(model['bonds'])==cn
    assert len(model['angles'])==cn*(cn-1)//2
    assert all(p['source']=='ZAFF_GFNFF_680_BONDED_CM5_TRANSFER.v1' for p in model['angles'])
    assert [a['atomic_charge'] for a in model['nonbonded_atoms']]==charges
    before=json.dumps(model,sort_keys=True)
    runtime=ZaffSeedDynamicsRuntime(model)
    assert runtime.electrostatic_excluded_pairs==()
    result=runtime.evaluate(xyz)
    direction=np.sin(np.arange(xyz.size)+.3).reshape(xyz.shape);h=1.e-5
    plus=runtime.evaluate(xyz+h*BOHR*direction);minus=runtime.evaluate(xyz-h*BOHR*direction)
    assert result.gradient_hartree_per_bohr@direction.ravel()==pytest.approx(
        (plus.energy_hartree-minus.energy_hartree)/(2*h),abs=2.e-8,rel=3.e-6)
    np.testing.assert_allclose(runtime.hessian_vector_product(xyz,direction),
        (plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*h),atol=2.e-7,rtol=3.e-6)
    assert json.dumps(model,sort_keys=True)==before


def test_gaussian_electrostatics_retains_bond_and_angle_pairs():
    import numpy as np
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime
    from matrix_zaff.nonbonded import gaussian_electrostatic_pair_components
    xyz=np.array([[0.,0.,0.],[2.2,0.,0.],[0.,2.2,0.]])
    q=np.array([.8,-.4,-.4])
    model=compile_zaff_seed_model(['Gd','F','F'],xyz,cm5_charges=q,
        mayer_bond_orders={(0,1):.7,(0,2):.7})
    assert model['topology_bonds']==[[0,1],[0,2]]
    assert len(model['angles'])==1
    operator=ZaffSeedDynamicsRuntime(model).electrostatics
    blocks=gaussian_electrostatic_pair_components(xyz/BOHR,(64,9,9))
    assert set(blocks)=={(0,1),(0,2),(1,2)}
    pieces={pair:q[pair[0]]*q[pair[1]]*block[0] for pair,block in blocks.items()}
    assert all(abs(v)>1.e-6 for v in pieces.values())
    assert operator.energy(xyz/BOHR)==pytest.approx(sum(pieces.values()),abs=1.e-12)


def test_cm5_force_transfer_never_substitutes_for_source_topological_eeq():
    p=bonded_angle_parameters(9,57,9,3,theta0_radian=2.,observed_angle_radian=2.,charges=(-.5,1.5,-.5))
    assert p['k_hartree_per_radian2']>0
    with pytest.raises(ValueError,match='source EEQ polarity'):
        bonded_angle_parameters(9,57,9,3,theta0_radian=2.,observed_angle_radian=2.,
            charges=(-.5,1.5,-.5),charge_model='GFNFF_TOPOLOGICAL_EEQ')
    neutral=bonded_bond_parameters(57,9,8,1,charge_i=1.5,charge_j=-.5)
    eeq=bonded_bond_parameters(57,9,8,1,charge_i=.2,charge_j=-.1,charge_model='GFNFF_TOPOLOGICAL_EEQ')
    assert neutral['d_e_hartree']!=eeq['d_e_hartree']
    with pytest.raises(ValueError,match='bonded charge model'):
        bonded_bond_parameters(57,9,8,1,charge_model='automatic')


def test_numpy_element_indices_preserve_both_heavy_atom_shifts():
    import numpy as np
    assert bonded_bond_parameters(np.int64(64),np.int64(53),8,1)==bonded_bond_parameters(64,53,8,1)
