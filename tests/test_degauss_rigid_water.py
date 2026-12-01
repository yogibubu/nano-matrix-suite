"""Independent curve/force and exploration checks for the imported water model."""
import numpy as np
import pytest
from scipy.special import erf
from matrix_zaff.rigid_water import rigid_water_model,RigidWaterMicrosolvation,degauss_double_exponential
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR,KCAL_PER_MOL_TO_HARTREE


def dimer():
    m=rigid_water_model()
    poses=np.array([[0.,0.,0.,0.,0.,0.],[5.6,.9,.3,.1,-.3,.5]])
    return m.coordinates_from_poses(poses).reshape(-1,3)


def test_parameters_and_gaussian_convention_against_published_kernel():
    m=rigid_water_model()
    assert sum(m.charges_e)==pytest.approx(0.,abs=1e-15)
    assert m.hoh_angle_degree==111.6457
    assert m.oh_distance_angstrom==.96796472
    xyz=dimer();runtime=RigidWaterMicrosolvation(2)
    expected=0.
    for i in range(3):
        for j in range(3):
            r=np.linalg.norm(xyz[i]-xyz[3+j]);sig=np.array(m.gaussian_sigmas_angstrom)*ANGSTROM_TO_BOHR
            expected+=m.charges_e[i]*m.charges_e[j]*erf(r/np.sqrt(2*(sig[i]**2+sig[j]**2)))/r
    actual=runtime.evaluate(xyz)
    assert actual.components_hartree['water_and_cross_electrostatics']==pytest.approx(expected,abs=1e-12)
    r=np.linalg.norm(xyz[0]-xyz[3])/ANGSTROM_TO_BOHR
    assert actual.components_hartree['short_range']==pytest.approx(m.oxygen_exppe.energy(r)*KCAL_PER_MOL_TO_HARTREE,abs=1e-13)
    single=RigidWaterMicrosolvation(1).evaluate(m.reference_geometry_bohr())
    assert abs(single.energy_hartree)<1e-12
    assert np.max(abs(single.gradient_hartree_per_bohr))<1e-11


def test_independent_interleaved_curve_check():
    source=degauss_double_exponential();fit=rigid_water_model().oxygen_exppe
    x=np.linspace(.8,5.,400);r=(x[:-1]+np.diff(x)/2)*source.r_min
    error=np.array([fit.energy(z)-source.derivatives(z).energy for z in r])
    assert np.sqrt(np.mean(error**2))<.002
    assert np.max(abs(error))<.016
    assert fit.derivatives(source.r_min).first==pytest.approx(0.,abs=1e-12)
    assert fit.energy(source.r_min)==pytest.approx(-source.epsilon,abs=1e-14)


def test_cartesian_gradient_and_rigid_validation():
    xyz=dimer();runtime=RigidWaterMicrosolvation(2,validate_rigid=False)
    analytic=runtime.evaluate(xyz).gradient_hartree_per_bohr
    h=1e-5;fd=np.empty_like(xyz)
    for i in range(xyz.size):
        d=np.zeros_like(xyz);d.flat[i]=h
        fd.flat[i]=(runtime.energy(xyz+d)-runtime.energy(xyz-d))/(2*h)
    np.testing.assert_allclose(analytic,fd,rtol=2e-6,atol=2e-10)
    np.testing.assert_allclose(analytic.sum(axis=0),0.,atol=1e-12)
    xyz[1,0]+=.01
    with pytest.raises(ValueError,match='not rigid'):RigidWaterMicrosolvation(2).evaluate(xyz)


def test_confinement_is_the_existing_tip3p_potential():
    from matrix_zaff.tip3p_fb import tip3p_fb_uvdw_confinement,TIP3P_FB_UVDW_TYPE
    xyz=dimer();xyz+=np.array([17.,0.,0.])
    axes=np.array([12.,13.,14.]);base=RigidWaterMicrosolvation(2).evaluate(xyz)
    bound=RigidWaterMicrosolvation(2,semiaxes_angstrom=axes).evaluate(xyz)
    wall=tip3p_fb_uvdw_confinement(np.zeros(3),axes*ANGSTROM_TO_BOHR,np.eye(3)).evaluate_single_type(xyz[::3],TIP3P_FB_UVDW_TYPE)
    assert bound.energy_hartree-base.energy_hartree==pytest.approx(wall.energy_hartree,abs=1e-12)
    expected=np.zeros_like(xyz);expected[::3]=wall.gradient_hartree_per_bohr.reshape(-1,3)
    np.testing.assert_allclose(bound.gradient_hartree_per_bohr-base.gradient_hartree_per_bohr,expected,atol=1e-12)


def test_sentinel_population_and_cypher_use_same_recipe():
    from matrix_sentinel.rigid_microsolvation import evaluate_rigid_water_population
    from matrix_cypher.cli import main
    poses=np.array([[[0.,0.,0.,0.,0.,0.],[5.6,.9,.3,.1,-.3,.5]],[[0.,0.,0.,0.,0.,0.],[6.1,.9,.3,.1,-.3,.5]]])
    serial=evaluate_rigid_water_population(poses,workers=1)
    parallel=evaluate_rigid_water_population(poses,workers=2)
    np.testing.assert_allclose(serial,parallel,atol=1e-13)
    assert serial[0]!=serial[1]
    assert callable(main)


def test_zaff_solute_is_added_once_and_cross_forces_are_analytic():
    from matrix_architect import build_zaff_seed_force_field
    model=build_zaff_seed_force_field(('He',),np.zeros((1,3)),None,
        charge_source='ORACLE electronegativity fallback (no QM)',bond_order_source='ORACLE Pauling fallback (no QM)').metadata['diagonal_seed_model']
    water=rigid_water_model();xyz=np.vstack(([[0.,0.,0.]],water.reference_geometry_bohr()+[6.,0.,0.]))
    runtime=RigidWaterMicrosolvation(1,solute_model=model,validate_rigid=False)
    value=runtime.evaluate(xyz);h=1e-5
    for i in range(xyz.size):
        d=np.zeros_like(xyz);d.flat[i]=h
        fd=(runtime.energy(xyz+d)-runtime.energy(xyz-d))/(2*h)
        assert value.gradient_hartree_per_bohr.flat[i]==pytest.approx(fd,abs=2e-9)
    assert value.energy_hartree==pytest.approx(sum(value.components_hartree.values()),abs=1e-13)


def test_cypher_cli_reads_degauss_charges_from_recipe(tmp_path):
    from matrix_cypher.cli import main
    pose=np.zeros((5,6));pose[:,:3]=np.array([[0.,0.,0.],[5.6,.9,.3],[-4.,1.,2.],[1.,5.,-2.],[-1.,-5.,1.]])
    frames=np.tile((rigid_water_model().coordinates_from_poses(pose)/ANGSTROM_TO_BOHR)[None,...],(2,1,1,1))
    source=tmp_path/'waters.npz';selected=tmp_path/'selected.npz';explicit=tmp_path/'explicit.npz'
    np.savez(source,frames_angstrom=frames,axes_angstrom=np.array([12.,13.,14.]))
    assert main(['rigid-solvent',str(source),str(selected),'--water-model','degauss-3p-exppe'])==0
    assert main(['rigid-solvent',str(source),str(explicit),'--site-charges',*[str(q) for q in rigid_water_model().charges_e]])==0
    with np.load(selected) as a,np.load(explicit) as b:
        assert a.files==b.files
        for key in a.files:
            if a[key].dtype.kind in 'fiuc':np.testing.assert_allclose(a[key],b[key],equal_nan=True)
            else:np.testing.assert_array_equal(a[key],b[key])


def test_radial_switch_force_and_cutoff():
    runtime=RigidWaterMicrosolvation(2)
    for distance in (10.,10.7,11.9,12.,12.1):
        xyz=runtime.water.coordinates_from_poses(np.array([[0.,0.,0.,0.,0.,0.],[distance*ANGSTROM_TO_BOHR,0.,0.,0.,0.,0.]])).reshape(-1,3)
        value=runtime.evaluate(xyz);h=1e-5;delta=np.zeros_like(xyz);delta[3:6,0]=h
        fd=(runtime.energy(xyz+delta)-runtime.energy(xyz-delta))/(2*h)
        assert np.sum(value.gradient_hartree_per_bohr[3:,0])==pytest.approx(fd,abs=2e-10)
        if distance>=12.:assert value.components_hartree['short_range']==0.
