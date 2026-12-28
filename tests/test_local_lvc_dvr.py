"""Reaction-path promotion must retain the induced kinetic cross terms."""
import numpy as np
import pytest
from matrix_trinity.local_lvc_dvr import partition_local_quadratic_fields,coordinate_direction_in_reference


def test_joint_reaction_path_map_preserves_complete_local_operators():
    initial=dict(potential_cm=np.array([[400.,0.,0.],[0.,700.,0.],[0.,0.,900.]]),
        kinetic_cm=np.diag([400.,700.,900.]),linear_cm=np.array([.01,-.02,.03]),constant_cm=0.)
    final=dict(potential_cm=np.array([[300.,35.,-20.],[35.,600.,10.],[-20.,10.,800.]]),
        kinetic_cm=np.array([[450.,5.,8.],[5.,690.,2.],[8.,2.,910.]]),
        linear_cm=np.array([30.,-70.,25.]),constant_cm=40000.)
    direction=np.array([.8,.6,0.]);coupling=np.ones((3,1,1));optical=np.arange(9.).reshape(3,1,3)
    packet=partition_local_quadratic_fields(initial,[final],reference_lengths_angstrom_sqrt_amu=[.3,.25,.2],
        active_direction_in_mass_frame=direction,linear_electronic_couplings_cm=coupling,
        optical_derivatives_au=optical,coordinate_basis_id='native')
    m=packet['old_dimensionless_from_promoted'];inv=np.linalg.inv(m)
    q=np.array([.3,-.2,.1]);p=np.array([.1,.4,-.3]);old=m@q;oldp=inv.T@p
    for source,target in zip([initial,final],[packet['initial'],*packet['final']]):
        expected=source['constant_cm']+source['linear_cm']@old+.5*old@source['potential_cm']@old+.5*oldp@source['kinetic_cm']@oldp
        actual=target['constant_cm']+target['linear_cm']@q+.5*q@target['potential_cm']@q+.5*p@target['kinetic_cm']@p
        assert actual==pytest.approx(expected,abs=2e-10)
    assert np.linalg.norm(packet['initial_kinetic_cross_cm'])>1
    np.testing.assert_allclose(np.einsum('i,iea->ea',q,packet['optical_derivatives_au']),np.einsum('i,iea->ea',old,optical),atol=1e-12)


def test_direction_with_external_motion_is_rejected():
    mapping=np.eye(3)[:,:2]
    projection,audit=coordinate_direction_in_reference(mapping,[1.,0.,0.],[1.])
    assert projection[0]==pytest.approx(1/.529177210903)
    with pytest.raises(ValueError,match='outside'):
        coordinate_direction_in_reference(mapping,[1.,0.,.1],[1.])


def test_independent_scalar_dvr_requires_no_electronic_pair_and_retains_mixed_kinetics():
    from matrix_dvr.analytic_surface import fit_analytic_surface
    from matrix_trinity.local_lvc_dvr import contract_local_dvr_operators
    q=np.linspace(-1.,1.,13)
    ground=fit_analytic_surface(q,500*q*q,degree=6,family='even_chebyshev')
    surfaces={s:fit_analytic_surface(q,(450+50*s)*q*q,degree=6,family='even_chebyshev') for s in range(2)}
    p=np.array([[30.,2.],[2.,600.]])
    initial=dict(potential_cm=np.diag([1000.,600.]),kinetic_cm=p,
        linear_cm=np.zeros(2),constant_cm=0.)
    final=[dict(initial,linear_cm=np.array([0.,20.+s])) for s in range(2)]
    packet=dict(initial=initial,final=final,electronic_origins_cm=[32000.,30000.],
        linear_couplings_cm=np.zeros((2,2,2)),frequencies_cm=[600.],
        transition_dipoles_au=np.array([[.4,0.,0.],[0.,.8,0.]]),
        optical_derivatives_au=np.ones((2,2,3))*.01)
    result=contract_local_dvr_operators(packet,ground,surfaces,None,paired_states=None,
        bounds=(-1.,1.),sine_count=24,quadrature_count=72,retained_count=8)
    h=result['final']['dvr_hamiltonian_cm']
    np.testing.assert_array_equal(h[:8,8:],np.zeros((8,8)))
    assert np.linalg.norm(result['initial']['dvr_mixed_momentum_imag_cm'])>0
    assert np.linalg.norm(result['final']['dvr_mixed_momentum_imag_cm'])>0
    # State identity follows the caller, even when energies reverse order.
    assert np.trace(h[:8,:8])>np.trace(h[8:,8:])
    packet['linear_couplings_cm'][1,0,1]=1e-20
    with pytest.raises(ValueError,match='zero promoted electronic couplings'):
        contract_local_dvr_operators(packet,ground,surfaces,None,paired_states=None,
            bounds=(-1.,1.),sine_count=24,quadrature_count=72,retained_count=8)


def test_initial_reference_alignment_transports_every_field_and_keeps_promoted_axis():
    from copy import deepcopy
    from matrix_trinity.local_lvc_dvr import align_local_initial_reference
    initial=dict(potential_cm=np.diag([500.,800.]),kinetic_cm=np.array([[30.,2.],[2.,800.]]),
        linear_cm=np.array([.1,.2]),constant_cm=0.)
    final=dict(potential_cm=np.array([[400.,40.],[40.,700.]]),kinetic_cm=np.array([[35.,3.],[3.,750.]]),
        linear_cm=np.array([2.,3.]),constant_cm=30000.)
    ref=dict(coordinate_basis_id='fixed',coordinate_map_bohr=np.eye(2),old_dimensionless_from_promoted=np.eye(2),
        labels=['s'],initial=initial,final=[final],frequencies_cm=[800.],
        linear_couplings_cm=np.array([[[2.]],[[3.]]]),optical_derivatives_au=np.array([[[1.,2.,3.]],[[4.,5.,6.]]]))
    source=deepcopy(ref);r=np.diag([1.,-1.]);source['old_dimensionless_from_promoted']=r
    for s in [source['initial'],*source['final']]:
        s['potential_cm']=r@s['potential_cm']@r;s['kinetic_cm']=r@s['kinetic_cm']@r;s['linear_cm']=r@s['linear_cm']
    source['linear_couplings_cm']=np.einsum('ki,kab->iab',r,ref['linear_couplings_cm'])
    source['optical_derivatives_au']=np.einsum('ki,kea->iea',r,ref['optical_derivatives_au'])
    actual=align_local_initial_reference(source,ref)
    for key in ('potential_cm','kinetic_cm','linear_cm'):
        np.testing.assert_array_equal(actual['initial'][key],ref['initial'][key])
        np.testing.assert_allclose(actual['final'][0][key],ref['final'][0][key],atol=1e-12)
    np.testing.assert_allclose(actual['optical_derivatives_au'],ref['optical_derivatives_au'],atol=1e-12)
    np.testing.assert_allclose(actual['linear_couplings_cm'],ref['linear_couplings_cm'],atol=1e-12)
    serialized=deepcopy(ref)
    for key in ('potential_cm','kinetic_cm','linear_cm'):
        serialized['initial'][key]=serialized['initial'][key].tolist()
    replay=align_local_initial_reference(source,serialized)
    assert isinstance(replay['initial']['kinetic_cm'],np.ndarray)
    source['initial']['potential_cm'][1,1]*=1.01
    with pytest.raises(ValueError,match='changes the initial Hamiltonian'):
        align_local_initial_reference(source,ref)
    source['old_dimensionless_from_promoted']=np.array([[1.,.1],[0.,1.]])
    with pytest.raises(ValueError,match='promoted coordinate'):
        align_local_initial_reference(source,ref)


def test_all_harmonic_control_restores_the_original_frame_without_a_dvr_mode():
    from matrix_trinity.local_lvc_dvr import harmonic_fields_from_local_partition
    initial=dict(potential_cm=np.diag([600.,800.]),kinetic_cm=np.diag([600.,800.]),
        linear_cm=np.array([.2,-.4]),constant_cm=0.)
    final=dict(potential_cm=np.array([[500.,30.],[30.,1000.]]),
        kinetic_cm=np.array([[620.,4.],[4.,780.]]),linear_cm=np.array([20.,40.]),constant_cm=30000.)
    derivative=np.array([[[.01,0.,0.]],[[.02,0.,0.]]])
    packet=partition_local_quadratic_fields(initial,[final],reference_lengths_angstrom_sqrt_amu=[.3,.2],
        active_direction_in_mass_frame=[.8,.6],linear_electronic_couplings_cm=np.zeros((2,1,1)),
        optical_derivatives_au=derivative,coordinate_basis_id='original')
    packet['transition_dipoles_au']=np.array([[.4,.1,0.]])
    fields=harmonic_fields_from_local_partition(packet)
    np.testing.assert_allclose(fields['initial']['frequencies_cm'],[600.,800.],atol=1e-10)
    np.testing.assert_allclose(fields['initial']['linear_cm'],initial['linear_cm'],atol=1e-12)
    for key in ('potential_cm','kinetic_cm'):
        np.testing.assert_allclose(fields['final'][key][0],final[key],atol=1e-10)
    np.testing.assert_allclose(fields['final']['linear_couplings_cm'][:,0,0],final['linear_cm'],atol=1e-12)
    np.testing.assert_allclose(fields['optical']['sam_derivatives_au'],derivative,atol=1e-12)
    assert fields['initial']['dvr_hamiltonian_cm'].shape==(1,1)


def test_harmonic_vg_restores_defining_identity_without_dense_round_trip_residuals():
    from matrix_trinity.local_lvc_dvr import harmonic_fields_from_local_partition
    from matrix_trinity.quadratic_thermofield import diabatic_quadratic_potential
    f=np.array([600.,800.,1100.]);g=np.zeros((3,2,2));g[:,0,1]=g[:,1,0]=[0.,35.,70.]
    origins=[30000.,32000.];q,response=diabatic_quadratic_potential(origins,np.repeat(np.diag(f)[None],2,axis=0),g)
    initial=dict(potential_cm=np.diag(f),kinetic_cm=np.diag(f),linear_cm=np.zeros(3),constant_cm=0.)
    final=[dict(potential_cm=q[k],kinetic_cm=np.diag(f),linear_cm=np.zeros(3),constant_cm=e) for k,e in enumerate(origins)]
    packet=partition_local_quadratic_fields(initial,final,reference_lengths_angstrom_sqrt_amu=[.3,.25,.2],
        active_direction_in_mass_frame=np.array([.8,.6,0.]),linear_electronic_couplings_cm=g,
        optical_derivatives_au=np.ones((3,2,3))*.01,coordinate_basis_id='original')
    packet.update(pes_model='VG',electronic_origins_cm=origins,transition_dipoles_au=np.ones((2,3)))
    fields=harmonic_fields_from_local_partition(packet)
    exact,report=diabatic_quadratic_potential(origins,np.repeat(np.diag(fields['initial']['frequencies_cm'])[None],2,axis=0),
        fields['final']['linear_couplings_cm'])
    np.testing.assert_array_equal(fields['final']['potential_cm'],exact)
    np.testing.assert_array_equal(fields['final']['kinetic_cm'],np.repeat(np.diag(fields['initial']['frequencies_cm'])[None],2,axis=0))
    assert fields['harmonic_reconstruction']['round_trip_error_cm']<1e-7
    packet['final'][0]['potential_cm'][1,1]+=1.
    with pytest.raises(ValueError,match='defining S0-curvature'):
        harmonic_fields_from_local_partition(packet)


def test_owned_dvr_contraction_preserves_tuning_mixed_fields_and_vertical_origins():
    from matrix_dvr.analytic_surface import fit_analytic_surface
    from matrix_dvr.even_spectral_pair import fit_even_spectral_pair
    from matrix_trinity.local_lvc_dvr import contract_local_dvr_operators
    coordinates=np.linspace(-1.,1.,13)
    ground=fit_analytic_surface(coordinates,500*coordinates**2,degree=6,family='even_chebyshev')
    scalar=fit_analytic_surface(coordinates,30000+450*coordinates**2,degree=6,family='even_chebyshev')
    pair_values=[]
    for q in coordinates:pair_values.append(np.linalg.eigvalsh([[1000+480*q*q,70*q],[70*q,2500+550*q*q]]))
    pair,_=fit_even_spectral_pair(coordinates,pair_values,degree=8)
    g=np.zeros((3,3,3));g[0,1,2]=g[0,2,1]=70.
    initial=dict(potential_cm=np.diag([1000.,600.,800.]),kinetic_cm=np.diag([30.,600.,800.]),linear_cm=np.zeros(3),constant_cm=0.)
    final=[]
    for e in range(3):
        q=np.diag([1000.,600.,800.]);q[0,1]=q[1,0]=30+e
        p=np.diag([30.,600.,800.]);p[0,2]=p[2,0]=2+e
        final.append(dict(potential_cm=q,kinetic_cm=p,linear_cm=np.array([0.,7.+e,11.+e]),constant_cm=30000.+1000*e))
    partition=dict(final=final,initial=initial,electronic_origins_cm=[30000.,31000.,32500.],
        linear_couplings_cm=g,frequencies_cm=[600.,800.],transition_dipoles_au=np.eye(3),
        optical_derivatives_au=np.ones((3,3,3))*.02)
    result=contract_local_dvr_operators(partition,ground,{0:scalar},pair,paired_states=(1,2),
        bounds=(-1.,1.),sine_count=32,quadrature_count=96,retained_count=12)
    tuning=result['final']['linear_couplings_cm']
    np.testing.assert_allclose(np.diagonal(tuning,axis1=1,axis2=2),[[7.,8.,9.],[11.,12.,13.]])
    assert np.linalg.norm(result['final']['dvr_mixed_potential_cm'])>0
    assert np.linalg.norm(result['final']['dvr_mixed_momentum_imag_cm'])>0
    assert result['initial']['dvr_hamiltonian_cm'].shape==(12,12)
    assert result['final']['dvr_hamiltonian_cm'].shape==(36,36)
    assert result['optical']['dvr_dipoles_au'].shape==(3,3,12,12)
def test_vg_uses_initial_curvature_before_retained_state_response_without_mutation():
    from copy import deepcopy
    from matrix_trinity.local_lvc_dvr import vertical_gradient_dvr_partition
    q0=np.array([[500.,25.],[25.,900.]])
    p0=np.array([[35.,2.],[2.,900.]])
    g=np.zeros((2,2,2));g[:,0,1]=g[:,1,0]=[25.,40.]
    source=dict(pes_model='VH',initial=dict(potential_cm=q0,kinetic_cm=p0),
        final=[dict(potential_cm=q0*.8,kinetic_cm=p0*1.1,linear_cm=np.array([2.,3.]),constant_cm=e)
            for e in [30000.,32000.]],electronic_origins_cm=[30000.,32000.],
        linear_couplings_cm=g,optical_derivatives_au=np.ones((2,2,3)))
    before=deepcopy(source);actual=vertical_gradient_dvr_partition(source)
    response=actual['curvature_response']['retained_state_curvature_response_cm']
    assert actual['pes_model']=='VG'
    for k in range(2):
        np.testing.assert_allclose(actual['final'][k]['potential_cm']+response[k],q0,atol=1e-12)
        np.testing.assert_array_equal(actual['final'][k]['kinetic_cm'],p0)
        np.testing.assert_array_equal(actual['final'][k]['linear_cm'],source['final'][k]['linear_cm'])
        np.testing.assert_array_equal(source['final'][k]['potential_cm'],before['final'][k]['potential_cm'])
    np.testing.assert_array_equal(actual['optical_derivatives_au'],source['optical_derivatives_au'])
    # Independent electronic diagonalization recovers the S0 adiabatic
    # curvature. This detects a missing or twice-subtracted response tensor.
    energies=np.asarray(source['electronic_origins_cm'])
    def levels(x):
        h=np.diag(energies)+np.einsum('k,kij->ij',x,g)
        for k,state in enumerate(actual['final']):
            h[k,k]+=state['linear_cm']@x+.5*x@state['potential_cm']@x
        return np.linalg.eigvalsh(h)
    step=.001
    for direction in (np.array([1.,0.]),np.array([0.,1.]),np.array([1.,1.])):
        numerical=(levels(step*direction)+levels(-step*direction)-2*energies)/step**2
        np.testing.assert_allclose(numerical,direction@q0@direction,atol=3e-5,rtol=0)
    source['pes_model']='AH'
    with pytest.raises(ValueError,match='common-geometry VH'):
        vertical_gradient_dvr_partition(source)
