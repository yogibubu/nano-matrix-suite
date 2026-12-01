"""Independent analytic flux tests; no QM jobs or external force-field fit."""
import json
import numpy as np
import pytest
from scipy.constants import atomic_mass, Boltzmann
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from matrix_kinetics.vrc_tst import CanonicalVRC, PivotFacet, RigidFragment, HARTREE_J
from matrix_kinetics.vrc_workflow import run_exploration


def atom(mass):
    return RigidFragment([[0., 0., 0.]], [mass])


def facet(radius):
    return PivotFacet((0., 0., 0.), (0., 0., 0.), radius)


def engine(potential=None, **kwargs):
    return CanonicalVRC(atom(12), atom(16), potential or (lambda x: np.zeros(len(x))),
                        potential_id='test-exact-zero.v1', rotationally_invariant=True, **kwargs)


def integrate(e, surfaces, temperatures=(100., 300., 1000.), **kwargs):
    return e.estimate(surfaces, temperatures, min_power=5, max_power=10,
                      replicates=4, relative_tolerance=.002, **kwargs)


def test_free_flux_matches_textbook_collision_and_units():
    result = integrate(engine(), [facet(4.)])
    mu = 12*16/(12+16)*atomic_mass
    expected = np.pi*(4.e-10)**2*np.sqrt(8*Boltzmann*np.array([100,300,1000])/(np.pi*mu))*1.e6
    np.testing.assert_allclose(result.rates_cm3_molecule_s, expected, rtol=3.e-14)
    assert result.converged


def test_interaction_energy_zero_and_temperature_reuse():
    seen = []
    def potential(x):
        seen.append(len(x))
        return np.full(len(x), .001)
    e = engine(potential)
    result = integrate(e, [facet(4.)], (200., 400.))
    free = integrate(engine(), [facet(4.)], (200., 400.))
    np.testing.assert_allclose(np.array(result.rates_cm3_molecule_s)/free.rates_cm3_molecule_s,
        np.exp(-.001*HARTREE_J/(Boltzmann*np.array([200,400]))), rtol=1.e-13)
    assert sum(seen) == 4*2**5  # no repeat PES evaluation for temperatures


def test_exposed_union_does_not_count_internal_sphere():
    union = integrate(engine(), [facet(2.), facet(4.)])
    outer = integrate(engine(), [facet(4.)])
    np.testing.assert_allclose(union.rates_cm3_molecule_s, outer.rates_cm3_molecule_s)
    assert union.exposed_fractions == (0., 1.)
    with pytest.raises(ValueError, match='duplicate'):
        integrate(engine(), [facet(4.), facet(4.)])


def test_anisotropic_haar_integral():
    # A diatomic body defines a physical axis. Potential -alpha*kT*cos(theta),
    # whose independent orientational average is sinh(alpha)/alpha.
    temperature, alpha = 300., 1.7
    b = RigidFragment([[0,0,-.5], [0,0,.5]], [8.,8.])
    def potential(x):
        center = x[:,1:].mean(axis=1)
        axis = x[:,2]-x[:,1]
        cosine = np.sum(axis*center, axis=1)/np.linalg.norm(center,axis=1)
        return -alpha*Boltzmann*temperature/HARTREE_J*cosine
    e = CanonicalVRC(atom(12), b, potential, potential_id='anisotropic.v1', rotationally_invariant=True)
    result = e.estimate([facet(4.)], (temperature,), min_power=8, max_power=15,
                        replicates=8, relative_tolerance=.002)
    free = integrate(engine(), [facet(4.)], (temperature,))
    np.testing.assert_allclose(result.rates_cm3_molecule_s[0]/free.rates_cm3_molecule_s[0],
                               np.sinh(alpha)/alpha, rtol=.002)
    assert result.converged


def test_pivot_metric_against_finite_generalized_coordinate_derivatives():
    a = RigidFragment([[0,0,0], [1,0,0], [0,1,0]], [12,1,1])
    b = RigidFragment([[0,0,0], [1,0,0], [0,1,1]], [16,1,1])
    f = PivotFacet((.3,.2,.1), (-.2,.4,.1), 4.)
    e = CanonicalVRC(a,b,lambda x:np.zeros(len(x)),potential_id='metric.v1',rotationally_invariant=True)
    seed = 987
    _, metric, _ = e._samples((f,), seed, 0, 3)
    u = qmc.Sobol(5,scramble=True,seed=seed).random_base2(3)
    z, phi = 2*u[:,0]-1, 2*np.pi*u[:,1]
    n = np.column_stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z))
    quat = np.column_stack((np.sqrt(1-u[:,2])*np.sin(2*np.pi*u[:,3]),
        np.sqrt(1-u[:,2])*np.cos(2*np.pi*u[:,3]),
        np.sqrt(u[:,2])*np.sin(2*np.pi*u[:,4]),np.sqrt(u[:,2])*np.cos(2*np.pi*u[:,4])))
    rotations = Rotation.from_quat(quat).as_matrix()
    for i, rotation in enumerate(rotations):
        center = 4*n[i]+f.pivot_a_angstrom-rotation@f.pivot_b_angstrom
        def distance(va,vb):
            return np.linalg.norm(center+Rotation.from_rotvec(vb).as_matrix()@rotation@f.pivot_b_angstrom
                -Rotation.from_rotvec(va).as_matrix()@f.pivot_a_angstrom)
        da,db = [],[]
        for axis in np.eye(3)*1.e-5:
            da.append((distance(axis,np.zeros(3))-distance(-axis,np.zeros(3)))/2.e-5*1.e-10)
            db.append((distance(np.zeros(3),axis)-distance(np.zeros(3),-axis))/2.e-5*1.e-10)
        expected = 1/(sum(a.masses_amu)*atomic_mass)+1/(sum(b.masses_amu)*atomic_mass)
        expected += np.array(da)@a.inverse_inertia@da
        expected += np.array(db)@rotation@b.inverse_inertia@rotation.T@db
        assert metric[i] == pytest.approx(expected, rel=2.e-9)


def test_restart_prefix_cache_and_thread_batches(tmp_path):
    first = engine(cache_directory=tmp_path, batch_size=7, workers=2, evaluator_thread_safe=True)
    r = integrate(first, [facet(4.)])
    def forbidden(x):
        raise AssertionError('cached evaluations must not be repeated')
    resumed = engine(forbidden, cache_directory=tmp_path)
    s = integrate(resumed, [facet(4.)])
    assert s.evaluated_configurations == 0
    assert s.rates_cm3_molecule_s == r.rates_cm3_molecule_s
    integrate(resumed, [facet(4.)], (500.,))
    # Doubling must acquire only the additional prefix.
    e = engine(cache_directory=tmp_path)
    e.estimate([facet(4.)], [300.], min_power=6,max_power=6,replicates=4)
    assert e.evaluated_configurations == 4*2**5


def test_variational_selection_and_independent_production():
    temperature = 300.
    c = Boltzmann*temperature/HARTREE_J*4**6/3
    def potential(x):
        r = np.linalg.norm(x[:,1]-x[:,0],axis=1)
        return -c/r**6
    e = engine(potential)
    result = e.variational_search([[facet(r)] for r in (3.,4.,5.)], [temperature],
                                  min_power=5,max_power=5,replicates=4)
    assert result['selected_indices'] == [1]
    assert result['boundary_optima'] == [False]
    assert result['production'][1].evaluated_configurations > 0
    assert result['converged']


@pytest.mark.parametrize('kind', ['ga', 'mc'])
def test_existing_sentinel_exploration_and_restart(tmp_path, kind):
    config = dict(strategy=kind,bounds=[[-2.,2.]],seed=7,
                  population_size=8,generations=3,steps=12,walkers=2)
    path = tmp_path/f'{kind}.json'
    def geometry(values):
        return [[0,0,0],[values[0],0,0]]
    def potential(x):
        return .001*x[:,1,0]**2
    kwargs = dict(config=config,reference=[0.],coordinate_to_cartesian=geometry,
        interaction_energy=potential,checkpoint_path=path,potential_id='harmonic.v1',coordinate_id='x.v1')
    r = run_exploration(**kwargs,cycles=2)
    assert len(r['records']) > 0
    r2 = run_exploration(**kwargs,cycles=2)
    assert r2 == r
    with pytest.raises(ValueError,match='another model'):
        run_exploration(**{**kwargs,'potential_id':'changed'},cycles=2)


def test_invalid_pivots_and_inputs():
    e = engine()
    with pytest.raises(ValueError, match='pivots'):
        integrate(e,[PivotFacet((1,0,0),(0,0,0),4)])
    with pytest.raises(ValueError):
        integrate(e,[facet(4.)], [np.nan])
    with pytest.raises(ValueError,match='thread-safe'):
        engine(workers=2)
    with pytest.raises(ValueError,match='invalid energy'):
        integrate(engine(lambda x: np.full(len(x),np.nan)),[facet(4.)])


def test_mifune_restart_with_analytic_adapter(tmp_path):
    from matrix_kinetics.vrc_workflow import run_dynamics_exploration
    from matrix_mifune.cartesian import AnalyticEvaluation
    class Potential:
        def energy_gradient(self,x):
            return AnalyticEvaluation(.5*np.sum(x*x),x)
    initial = tmp_path/'initial.npz'
    np.savez_compressed(initial,coordinates_bohr=np.array([[0,0,0],[1,0,0]]),
        velocities_bohr_per_atomic_time=np.zeros((2,3)),masses_electron=np.array([12,16])*1822.888486209,
        mobile_atoms=np.ones(2,dtype=bool))
    kwargs = dict(initial_state_path=initial, output_path=tmp_path/'trajectory.npz',
        checkpoint_path=tmp_path/'checkpoint.json', evaluator=Potential(),
        config=dict(steps=2,resume_horizon='total',integrator=dict(kind='velocity-verlet',time_step_atomic=.001)))
    result = run_dynamics_exploration(**kwargs)
    assert result.completed_steps == 2
    resumed = run_dynamics_exploration(**{**kwargs,'config':{**kwargs['config'],'steps':3}},resume=True)
    assert resumed.completed_steps == 3


def test_zaff_energy_gradient_unit_adapter_and_rigid_motion_check(tmp_path):
    from matrix_architect.model import ZaffForceField, save_force_field
    from matrix_kinetics.vrc_workflow import ZaffInteraction, check_rigid_motion_invariance
    reference = np.array([[0.,0.,0.],[1.,0.,0.]])
    model = ZaffForceField(atoms=('H','H'),reference_coordinates_angstrom=reference,
        energy_reference_hartree=-1.,hessian_hartree_per_bohr2=np.eye(6)*.02,
        coordinate_contract={'basis':'PIC+SONIC'})
    path = save_force_field(tmp_path/'field.json',model)
    evaluator = ZaffInteraction.from_artifact(path,separated_energy_hartree=-1.,
                                             energy_zero_provenance='analytic test reference')
    from scipy.constants import physical_constants
    bohr_A = physical_constants['Bohr radius'][0]*1.e10
    xyz = reference.copy(); xyz[1,0] += .1*bohr_A
    energy = evaluator(np.array([xyz]))
    point = evaluator.energy_gradient(xyz/bohr_A)
    assert point.energy_hartree == pytest.approx(energy[0])
    assert point.gradient_hartree_per_bohr.shape == (2,3)
    assert point.gradient_hartree_per_bohr[1,0] == pytest.approx(.002,rel=2.e-8)
    # This Cartesian reference harmonic field is intentionally not a capture PES.
    with pytest.raises(ValueError,match='rigid-motion'):
        check_rigid_motion_invariance(evaluator,xyz[None])
    check_rigid_motion_invariance(lambda x:np.linalg.norm(x[:,1]-x[:,0],axis=1),xyz[None])


def test_architect_capture_fit_owner_uses_excluded_data():
    from matrix_kinetics.vrc_workflow import fit_zaff_capture_residual
    radii = np.linspace(3.,9.,12)
    features = np.ones((12,1))
    prior = lambda r,angular:np.zeros(3)
    jets = np.array([[2*np.exp(-.8*(r-3))*(-.8)**order for order in range(3)] for r in radii])
    model = fit_zaff_capture_residual(prior,radii,features,jets,
        validation_indices=[2,7],provenance='synthetic acquired jets',
        exponents_per_angstrom=(.8,),tolerances=(1.e-8,1.e-8,1.e-8))
    assert model.qualification['qualified']
    np.testing.assert_allclose(model.jets(4.2,[1.]),
        [2*np.exp(-.8*1.2)*(-.8)**order for order in range(3)],atol=1.e-10)


def test_cli_records_bounded_search_and_boundary_optimum(tmp_path):
    from matrix_architect.model import ZaffForceField, save_force_field
    from matrix_kinetics.vrc_cli import main
    model = ZaffForceField(atoms=('H','H'),reference_coordinates_angstrom=np.zeros((2,3)),
        energy_reference_hartree=-1.,hessian_hartree_per_bohr2=np.zeros((6,6)),
        coordinate_contract={'basis':'PIC+SONIC'})
    save_force_field(tmp_path/'constant.json',model)
    request = dict(schema='matrix.vrc.request.v1',coordinate_mode='explicit-pivots-reference',
        zaff_artifact='constant.json',
        separated_energy_hartree=-1.,energy_zero_provenance='constant analytic fixture',
        rotationally_invariant=True,long_range_description='zero interaction analytic fixture',
        fragments=[dict(coordinates_angstrom=[[0,0,0]],masses_amu=[mass]) for mass in (1,1)],
        cache_directory='cache',temperatures_kelvin=[300.],
        surfaces=[[dict(pivot_a_angstrom=[0,0,0],pivot_b_angstrom=[0,0,0],radius_angstrom=r)] for r in (3,4,5)],
        quadrature=dict(min_power=3,max_power=3,replicates=2))
    path = tmp_path/'request.json'; path.write_text(json.dumps(request))
    output = tmp_path/'result.json'
    assert main([str(path),str(output)]) == 2  # boundary optimum is explicitly unresolved
    result = json.loads(output.read_text())
    assert result['converged']
    assert result['boundary_optima'] == [True]
    assert result['selected_indices'] == [0]
    assert result['production']['0']['potential_id']


def test_smith_link_pose_owner_is_reused(tmp_path):
    from matrix_smith.models import GICDefinition, GICPrimitive, FrozenGIC
    from matrix_kinetics.vrc_workflow import run_link_pose_exploration
    xyz = ((0.,0.,0.),(.9,0.,0.),(-.2,.8,0.),
           (3.,0.,0.),(3.9,0.,0.),(2.8,.8,0.))
    primitives = tuple(GICPrimitive(identifier=f'P{i}',name=f'pose{i}',
        family='FRAG_TRANSLATION' if i < 3 else 'FRAG_ORIENTATION',
        function='FTRANS' if i < 3 else 'FROT',atoms=(4,5,6),ref_atoms=(1,2,3),
        mode=i%3,refs=('F002','F001'),frame_atoms=(6,4),ref_frame_atoms=(3,1)) for i in range(6))
    gics = tuple(FrozenGIC(identifier=f'G{i}',name=p.name,family=p.family,irrep='A',
        primitive_id=p.identifier,gaussian_expression=p.gaussian_expression(),
        coefficients=((p.identifier,1.),)) for i,p in enumerate(primitives))
    definition = GICDefinition(backend='test',point_group='C1',symmetrize=False,
        target_rank=6,rank=6,candidate_count=6,reference_coordinates_angstrom=xyz,
        primitives=primitives,gics=gics)
    observed = []
    def energy(geometries):
        observed.extend(geometries)
        return np.zeros(len(geometries))
    result = run_link_pose_exploration(definition,
        dict(strategy='ga',bounds=[[2.,4.],[-1.,1.],[-1.,1.],[-1.,1.],[-1.,1.],[-1.,1.]],
             population_size=8,generations=1,seed=3),energy,
        cycles=1,checkpoint_path=tmp_path/'pose.json',potential_id='zero',coordinate_id='smith.frozen')
    assert result['records']
    for point in observed:
        np.testing.assert_allclose(point[:3],xyz[:3],atol=1.e-12)
        assert np.linalg.norm(point[4]-point[3]) == pytest.approx(.9)


def _automatic_atom_contract():
    from matrix_chem import (OracleSonicContract,PrimaryTopology,FragmentMembership,
        ContactEndpoint,AuxiliaryContact,PrimitiveCandidate,primary_topology_hash,
        ORACLE_SONIC_CONTRACT_SCHEMA,ORACLE_SONIC_CONTRACT_OWNER)
    from matrix_smith.models import GICDefinition,GICPrimitive,FrozenGIC
    from matrix_chem.geometry_identity import geometry_array_sha256
    # Deliberately reverse the fragment order relative to the ZAFF atom list.
    groups = (FragmentMembership('A',(2,)),FragmentMembership('B',(1,)))
    xyz = ((0.,0.,0.),(4.,0.,0.))
    topology = PrimaryTopology(2,(1,8),(),(),groups,
        primary_topology_hash((1,8),(),(),groups),0,((1,2),))
    candidate = PrimitiveCandidate('CONTACT','R',(1,2),0,(),(),'CAPTURE_DISTANCE',
        'ANGSTROM','C1','AUXILIARY_CONTACTS','test owner',
        analytic_wilson_row=(-1.,0.,0.,1.,0.,0.))
    contact = AuxiliaryContact('C1','HYDROGEN_BOND',ContactEndpoint('ATOM','1'),
        ContactEndpoint('ATOM','2'),.8,4.,(),1.,1.,'ORACLE', '1',('A','B'),'O1',0,'OPEN',
        ('CONTACT',),'frozen automatic test')
    oracle = OracleSonicContract(ORACLE_SONIC_CONTRACT_SCHEMA,ORACLE_SONIC_CONTRACT_OWNER,
        topology,(),(),(contact,),(candidate,),0,0,'test',
        reference_geometry_sha256=geometry_array_sha256(('H','O'),np.array(xyz)),
        geometry_identity_payload_sha256='0'*64)
    primitive = GICPrimitive('CONTACT','contact','CAPTURE_DISTANCE','R',(1,2),
                             semantic_id='C1',semantic_type='AUXILIARY_CONTACTS')
    # A non-unit coefficient checks that the retained ESALC, not the bare R,
    # is evaluated by the binding.
    gic = FrozenGIC('Q1','q1','CAPTURE_DISTANCE','A','CONTACT','NONE',(('CONTACT',2.),))
    smith = GICDefinition('test','C1',False,1,1,1,xyz,(primitive,),(gic,))
    return oracle,smith


def test_automatic_oracle_sites_smith_combinations_and_atom_order():
    from matrix_kinetics import compile_oracle_smith_surfaces
    oracle,smith = _automatic_atom_contract()
    binding = compile_oracle_smith_surfaces(oracle,smith,[1.,16.],[3.,4.,5.])
    assert binding.provenance['pivot_input'].startswith('none')
    assert binding.provenance['attachment_records'][0]['primitive_candidate_ids'] == ['CONTACT']
    assert binding.fragment_atoms == ((2,),(1,))
    xyz_internal = np.array([[[4.,0.,0.],[0.,0.,0.]]])
    np.testing.assert_allclose(binding.esalc_values(xyz_internal),[[8.]])
    seen = []
    def interaction(x):
        seen.extend(x)
        return np.zeros(len(x))
    e = binding.engine(interaction,potential_id='zero.v1',rotationally_invariant=True)
    result = integrate(e,binding.surfaces[1])
    assert result.converged
    # A (atom 2) is at COM origin in the quadrature; the owner must receive it
    # in column 2, independent of how ORACLE orders fragments.
    assert all(np.linalg.norm(x[1]) < 1.e-14 for x in seen)
    assert all(np.linalg.norm(x[0]) == pytest.approx(4.) for x in seen)


def test_automatic_rejects_stale_reference_or_missing_owner_sites():
    from dataclasses import replace
    from matrix_kinetics import compile_oracle_smith_surfaces
    oracle,smith = _automatic_atom_contract()
    with pytest.raises(ValueError,match='different Cartesian'):
        compile_oracle_smith_surfaces(oracle,replace(smith,
            reference_coordinates_angstrom=((0,0,0),(5,0,0))),[1,16],[3,4])
    with pytest.raises(ValueError,match='attachment contacts'):
        compile_oracle_smith_surfaces(replace(oracle,auxiliary_contacts=(),primitive_candidates=()),
                                      smith,[1,16],[3,4])


def test_automatic_nonlinear_site_frames_and_complete_relative_esalc_span():
    from dataclasses import replace
    from matrix_chem import (FragmentMembership,PrimaryTopology,StructuralSite,ContactEndpoint,
                            primary_topology_hash)
    from matrix_smith.models import GICPrimitive,FrozenGIC
    from matrix_kinetics import compile_oracle_smith_surfaces
    from matrix_chem.geometry_identity import geometry_array_sha256
    oracle,smith = _automatic_atom_contract()
    xyz = np.array([[0,0,0],[.9,0,0],[-.2,.8,0],[4,0,0],[4.9,0,0],[3.8,.8,0]],float)
    groups = (FragmentMembership('A',(1,2,3)),FragmentMembership('B',(4,5,6)))
    bonds = ((1,2),(1,3),(4,5),(4,6))
    numbers = (8,1,1,8,1,1)
    topology = PrimaryTopology(6,numbers,bonds,(),groups,
        primary_topology_hash(numbers,bonds,(),groups),0,((1,2,3,4,5,6),))
    site = StructuralSite('SITE','CENTROID',(1,2,3),('A',),tuple(xyz[:3].mean(axis=0)),
        tuple(map(tuple,np.eye(3))),True,1.,'ORACLE','1','frozen center')
    direction = xyz[3]-np.array(site.center_angstrom)
    direction /= np.linalg.norm(direction)
    row = np.zeros((6,3)); row[:3] = -direction/3; row[3] = direction
    candidate = replace(oracle.primitive_candidates[0],function='FCA_DIST',atoms=(1,2,3),
        ref_atoms=(4,),refs=('SITE',),analytic_wilson_row=tuple(row.ravel()))
    contact = replace(oracle.auxiliary_contacts[0],endpoint_a=ContactEndpoint('STRUCTURAL_SITE','SITE'),
        endpoint_b=ContactEndpoint('ATOM','4'))
    oracle = replace(oracle,primary_topology=topology,structural_sites=(site,),auxiliary_contacts=(contact,),
        primitive_candidates=(candidate,),reference_geometry_sha256=geometry_array_sha256(
            ('O','H','H','O','H','H'),xyz))
    primitives = tuple(GICPrimitive(f'P{i}',f'pose{i}',
        'FRAG_TRANSLATION' if i<3 else 'FRAG_ORIENTATION','FTRANS' if i<3 else 'FROT',
        (4,5,6),mode=i%3,ref_atoms=(1,2,3),frame_atoms=(6,4),ref_frame_atoms=(3,1)) for i in range(6))
    gics = tuple(FrozenGIC(f'Q{i}',p.name,p.family,'A',p.identifier,'NONE',((p.identifier,1.),))
                 for i,p in enumerate(primitives))
    smith = replace(smith,reference_coordinates_angstrom=tuple(map(tuple,xyz)),primitives=primitives,
                    gics=gics,rank=6,target_rank=6,candidate_count=6)
    binding = compile_oracle_smith_surfaces(oracle,smith,[16,1,1,16,1,1],[3.,4.,5.])
    assert binding.provenance['tangent_qualification']['physical_relative_rank'] == 6
    center_a = np.average(xyz[:3],axis=0,weights=[16,1,1])
    np.testing.assert_allclose(binding.surfaces[0][0].pivot_a_angstrom,xyz[:3].mean(axis=0)-center_a)
    # The actual six pose ESALCs, including the frozen FROT gauge, are callable.
    centered = np.concatenate((binding.fragments[0].coordinates_angstrom,
                               binding.fragments[1].coordinates_angstrom+[4.,0.,0.]))
    assert binding.esalc_values(centered[None]).shape == (1,6)
    with pytest.raises(ValueError,match='incomplete'):
        compile_oracle_smith_surfaces(oracle,replace(smith,gics=gics[:3],rank=3,target_rank=3),
                                     [16,1,1,16,1,1],[3.,4.,5.])


def test_capture_water_batch_matches_existing_scalar_owners():
    from matrix_kinetics.vrc_workflow import RigidWaterDimerInteraction
    from matrix_zaff.rigid_water import RigidWaterMicrosolvation
    from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR,KCAL_PER_MOL_TO_HARTREE
    source=RigidWaterDimerInteraction('degauss-reference')
    fit=RigidWaterDimerInteraction('exp-pe')
    poses=np.array([[0,0,0,0,0,0],[6.1,.7,.2,.1,-.3,.5]],float)
    geometries=[]
    for delta in (0.,.6,2.):
        shifted=poses.copy();shifted[1,0]+=delta
        geometries.append(source.water.coordinates_from_poses(shifted).reshape(6,3)/ANGSTROM_TO_BOHR)
    geometries=np.array(geometries)
    scalar=RigidWaterMicrosolvation(2,pair_switch_angstrom=90.,pair_cutoff_angstrom=100.)
    expected=np.array([scalar.energy(x*ANGSTROM_TO_BOHR) for x in geometries])
    np.testing.assert_allclose(fit(geometries),expected,atol=2.e-13,rtol=0)
    radii=np.linalg.norm(geometries[:,0]-geometries[:,3],axis=1)
    reference=expected+np.array([source.radial.derivatives(r).energy-fit.radial.energy(r) for r in radii])*KCAL_PER_MOL_TO_HARTREE
    np.testing.assert_allclose(source(geometries),reference,atol=2.e-13,rtol=0)
    for model in (source,fit):
        from matrix_kinetics.vrc_workflow import check_rigid_motion_invariance
        check_rigid_motion_invariance(model,geometries)


def test_gaussian_cross_energy_two_batched_partners_preserves_scalar_contract():
    from matrix_zaff.nonbonded import gaussian_cross_interaction_energies as energy
    rng=np.random.default_rng(708)
    left=rng.normal(size=(5,3,3));right=rng.normal(size=(5,2,3))+5.
    lq=np.array([-.8,.4,.4]);rq=np.array([-.5,.5])
    lw=np.array([.6,.3,.3]);rw=np.array([.5,.3])
    batch=energy(left,lq,lw,right,rq,rw)
    scalar=np.array([energy(a,lq,lw,b,rq,rw)[0] for a,b in zip(left,right)])
    np.testing.assert_allclose(batch,scalar,atol=1.e-15)
    np.testing.assert_allclose(batch,energy(right,rq,rw,left,lq,lw),atol=1.e-15)
    np.testing.assert_allclose(energy(left,lq,lw,right[0],rq,rw),
        [energy(a,lq,lw,right[0],rq,rw)[0] for a in left],atol=1.e-15)
    with pytest.raises(ValueError,match='dimensions'):
        energy(left,lq,lw,right[:2],rq,rw)


def test_radial_batch_owners_match_scalar_formulas():
    from matrix_zaff.rigid_water import rigid_water_model,degauss_double_exponential
    radii=np.geomspace(1.,50.,80)
    for model in (rigid_water_model().oxygen_exppe,degauss_double_exponential()):
        expected=[model.derivatives(r).energy for r in radii]
        np.testing.assert_allclose(model.energies(radii),expected,rtol=2.e-14,atol=1.e-13)
        with pytest.raises(ValueError):
            model.energies([0.,3.])


def test_variational_budget_concentrates_on_competitive_surfaces(monkeypatch):
    from dataclasses import replace
    e=engine()
    base=integrate(e,[facet(4.)],(300.,))
    def estimate(surface,temperatures,**settings):
        radius=surface[0].radius_angstrom
        if radius==4.:
            return replace(base,rates_cm3_molecule_s=(1.e-9,),standard_errors_cm3_molecule_s=(1.e-13,),
                           level_changes_cm3_molecule_s=(1.e-13,),converged=True)
        return replace(base,rates_cm3_molecule_s=(1.e-7,),standard_errors_cm3_molecule_s=(1.e-9,),
                       level_changes_cm3_molecule_s=(1.e-9,),converged=False)
    monkeypatch.setattr(e,'estimate',estimate)
    result=e.variational_search([[facet(r)] for r in (3.,4.,5.)],[300.])
    assert result['converged']
    assert result['competitive_indices']==[1]
    assert result['screened_indices']==[0,2]


def test_production_converges_only_temperatures_assigned_to_each_surface():
    temperature=300.
    c=Boltzmann*temperature/HARTREE_J*4**6/3
    e=engine(lambda x:-c/np.linalg.norm(x[:,1]-x[:,0],axis=1)**6)
    temperatures=[temperature,temperature*(4/5)**6]
    result=e.variational_search([[facet(r)] for r in (2.,3.,4.,5.,6.)],temperatures,
                                min_power=4,max_power=4,replicates=2)
    assert result['selected_indices']==[2,3]
    assert result['production_temperature_indices']=={2:[0],3:[1]}
    assert result['production'][2].temperatures_kelvin==(temperatures[0],)
    assert result['production'][3].temperatures_kelvin==(temperatures[1],)
    assert result['rates_cm3_molecule_s'][1]==result['production'][3].rates_cm3_molecule_s[0]
    assert result['converged']
