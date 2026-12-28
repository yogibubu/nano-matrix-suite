import numpy as np
from matrix_trinity.omega_quadrupoles import gaussian_high_derivatives,quadrupole_basis,QuadrupolarInteraction,omega_fqfmu_quadrupole_fields
from matrix_trinity.omega_fqfmu import _kernel,published_material,omega_fqfmu_fields


def test_analytic_gaussian_derivatives_match_independent_differentiation():
    for vector in (np.array([.002,.001,.003]),np.array([1.2,-.6,2.1])):
        h=1e-4;third,fourth=gaussian_high_derivatives(vector,1.3)
        for k in range(3):
            step=np.eye(3)[k]*h
            fd=(_kernel(vector+step,1.3)[2]-_kernel(vector-step,1.3)[2])/(2*h)
            np.testing.assert_allclose(third[:,:,k],fd,atol=2e-8,rtol=2e-7)
            fd=(gaussian_high_derivatives(vector+step,1.3,3)-gaussian_high_derivatives(vector-step,1.3,3))/(2*h)
            np.testing.assert_allclose(fourth[:,:,:,k],fd,atol=2e-8,rtol=2e-7)


def test_gaussian_quadrupole_self_energy_fixes_the_static_radius():
    b=quadrupole_basis();beta=53.81638688112861
    r=(2*np.sqrt(2)*beta/(15*np.sqrt(np.pi)))**.2
    _,fourth=gaussian_high_derivatives(np.zeros(3),np.sqrt(2)*r)
    self_energy=np.einsum('ijkl,mij,nkl->mn',fourth,b,b)/3
    np.testing.assert_allclose(self_energy,np.eye(5)/beta,atol=1e-16)


def test_zero_quadrupole_response_recovers_original_fields_exactly():
    sites=[[-3,0,0],[3,0,0]];probe=[0,0,7];m=published_material('Ag');constants=[[500.,.05,3.],[600.,.06,4.]]
    fields=omega_fqfmu_quadrupole_fields([514.5,550.],atoms_bohr=sites,probe_bohr=probe,material=m,optical_constants=constants,quadrupole_polarizability=0.,quadrupole_static=0.)
    reference=np.stack([omega_fqfmu_fields([514.5,550.],atoms_bohr=sites,probe_bohr=probe,material=m,optical_constants=constants,polarization=np.eye(3)[i]) for i in range(3)],axis=-1)
    np.testing.assert_array_equal(fields,reference)


def test_quadrupole_coulomb_interactions_are_reciprocal():
    interaction=QuadrupolarInteraction([[-3,0,0],[3,0,0],[0,2,1]],published_material('Ag'),54.)
    random=np.random.default_rng(42);n=interaction.n
    a=random.normal(size=9*n);b=random.normal(size=9*n)
    def apply(v):return np.concatenate(interaction.couplings(v[:n],v[n:4*n],v[4*n:]))
    np.testing.assert_allclose(a@apply(b),b@apply(a),atol=1e-14)


def test_nonzero_quadrupoles_have_matching_direct_and_iterative_solutions():
    options=dict(atoms_bohr=[[-3,0,0],[3,0,0]],probe_bohr=[[0,0,7],[1,1,6]],material=published_material('Ag'),optical_constants=[[500.,.05,3.],[600.,.06,4.]],quadrupole_polarizability=[67.+2j,65.+3j],quadrupole_static=54.,return_response=True)
    direct=omega_fqfmu_quadrupole_fields([514.5,550.],solver='direct',**options)
    iterative=omega_fqfmu_quadrupole_fields([514.5,550.],solver='matrix_free',**options)
    for name in ('fields','charge','dipoles','quadrupoles_bohr2'):
        np.testing.assert_allclose(getattr(direct,name),getattr(iterative,name),atol=2e-10,rtol=2e-9)
    assert np.max(abs(direct.quadrupoles_bohr2))>1e-5
    assert np.max(abs(direct.charge.sum(axis=1)))<1e-10


def test_tiled_quadrupole_action_matches_cached_dense_action():
    model=QuadrupolarInteraction([[-3,0,0],[3,0,0],[0,2,1]],published_material('Ag'),54.)
    matrix,_=model.operator(-.1-.002j,35.+4j,67.+2j)
    model.cached=None;model.base_dense=None
    action,_=model.operator(-.1-.002j,35.+4j,67.+2j)
    v=np.random.default_rng(42).normal(size=27)+.2j
    np.testing.assert_allclose(action@v,matrix@v,rtol=2e-13,atol=2e-13)


def test_quadrupolar_fields_transform_with_the_geometry():
    sites=np.array([[-3,0,0],[3,0,0],[0,2,1.]])
    probe=np.array([1.,2.,8.])
    rotation=np.array([[0.,-1.,0.],[0.,0.,1.],[-1.,0.,0.]])
    opts=dict(material=published_material('Ag'),optical_constants=[[500.,.05,3.],[600.,.06,4.]],quadrupole_polarizability=[67.+2j],quadrupole_static=54.)
    a=omega_fqfmu_quadrupole_fields([514.5],atoms_bohr=sites,probe_bohr=probe,**opts)
    b=omega_fqfmu_quadrupole_fields([514.5],atoms_bohr=sites@rotation.T+2.,probe_bohr=probe@rotation.T+2.,**opts)
    np.testing.assert_allclose(b,np.einsum('ij,wjk,lk->wil',rotation,a,rotation),atol=2e-12)


def test_standard_sers_request_includes_complex_quadrupoles(tmp_path):
    import json
    from matrix_trinity.sers import run_sers_protocol,sers_stokes_lines
    from matrix_trinity.omega_quadrupoles import omega_fqfmu_quadrupole_response
    tensors=np.array([np.diag([1.,2.,3.])+1j*np.eye(3)*.1])
    wave=np.array([514.5,1e7/(1e7/514.5-1000.)])
    material=published_material('Ag');constants=[[500.,.05,3.],[600.,.06,4.]]
    ram=dict(schema='matrix.trinity.raman_tensors.v1',units='angstrom^2/sqrt(amu)',laser_nm=514.5,damping_hartree=.0037,modes=[dict(mode=1,shift_cm=1000.,tensor=np.stack((tensors[0].real,tensors[0].imag),axis=-1).tolist())])
    (tmp_path/'raman.json').write_text(json.dumps(ram))
    settings=dict(atoms_bohr=[[-3,0,0],[3,0,0]],probe_bohr=[0,0,7],material=material,optical_constants=constants,incident=[[0.,0.],[0.,0.],[1.,0.]],detector=[[0.,0.],[0.,0.],[1.,0.]],print_multipoles=True,
                  quadrupoles=dict(static_bohr5=54.,polarizability_bohr5=[[67.,2.],[65.,3.]]))
    request=dict(schema='matrix.trinity.sers_request.v1',raman_tensors='raman.json',laser_nm=514.5,temperature_k=298.,grid_cm=dict(start=900,stop=1100,step=5,fwhm=10),omega_fqfmu=settings)
    path=tmp_path/'request.json';path.write_text(json.dumps(request))
    result=run_sers_protocol(path)
    direct=omega_fqfmu_quadrupole_response(wave,atoms_bohr=settings['atoms_bohr'],probe_bohr=settings['probe_bohr'],material=material,optical_constants=constants,quadrupole_polarizability=[67.+2j,65.+3j],quadrupole_static=54.,polarization=[0,0,1.],return_response=True)
    lines=sers_stokes_lines([1000.],tensors,laser_nm=514.5,excitation=direct.fields[0],reciprocal=direct.fields[1:],temperature_k=298.)
    np.testing.assert_allclose(result['intensity_complex'],lines.complex_tensor,rtol=1e-13)
    np.testing.assert_allclose(result['metal_response']['quadrupoles_bohr2'],np.stack((direct.quadrupoles_bohr2.real,direct.quadrupoles_bohr2.imag),axis=-1))
    assert result['metal_response']['quadrupole_width_bohr']>0
    settings['quadrupoles']=dict(static_bohr5=0.,polarizability_bohr5=[[0.,0.],[0.,0.]])
    path.write_text(json.dumps(request));zero=run_sers_protocol(path)
    del settings['quadrupoles']
    path.write_text(json.dumps(request));original=run_sers_protocol(path)
    np.testing.assert_array_equal(zero['intensity_complex'],original['intensity_complex'])


def test_standard_metal_response_request_includes_complex_quadrupoles():
    from matrix_trinity.metal_response import run_metal_response
    settings=dict(atoms_bohr=[[-3,0,0],[3,0,0]],probe_bohr=[0,0,7],material=published_material('Ag'),optical_constants=[[500.,.05,3.],[600.,.06,4.]],polarization=[[0.,0.],[0.,0.],[1.,0.]],
                  quadrupoles=dict(static_bohr5=54.,polarizability_bohr5=[[67.,2.]]))
    result=run_metal_response(dict(wavelength_nm=[514.5],omega_fqfmu=settings))
    assert np.asarray(result['quadrupoles_au']).shape==(1,2,3,3,2)
    assert abs(np.sum(np.asarray(result['charge'])[0,:,0]))<1e-10
    assert result['extinction_bohr2'][0]>0
