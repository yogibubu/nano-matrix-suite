import numpy as np

from matrix_trinity.omega_fqfmu import HARTREE_NM, omega_fqfmu_fields


def test_single_site_at_origin_has_only_the_induced_gaussian_dipole():
    material = dict(tau=1633.608, plasma_frequency=0.330, atom_density=0.00867,
                    area=9.61, neighbor_distance=5.45, fermi_steepness=12.,
                    fermi_scale=1.1, hardness=0.4829, charge_width=3.378, dipole_width=2.369)
    incident = np.array([1., 1j, 0.])
    wave = 355.
    w = HARTREE_NM / wave
    alpha = ((.1 + 1.4j)**2 - 1 + .330**2 / (w * (w + 1j / 1633.608))) / (4 * np.pi * .00867)
    hessian_at_origin = -4 / (3 * np.sqrt(np.pi) * material["dipole_width"]**3)
    result = omega_fqfmu_fields(wave, atoms_bohr=[[0., 0., 0.]], probe_bohr=[0., 0., 0.],
                                material=material, optical_constants=[[350., .1, 1.4], [360., .1, 1.4]],
                                polarization=incident)
    np.testing.assert_allclose(result, incident * (1 + hessian_at_origin * alpha), rtol=2e-15)


def test_matrix_free_response_recovers_dense_fields_and_multipoles():
    sites = [[-4.1, 0., 0.], [4.1, 0., 0.], [0., 4.1, 0.], [0., 0., -4.1]]
    material = dict(tau=1633.608, plasma_frequency=0.330, atom_density=0.00867,
                    area=9.61, neighbor_distance=5.45, fermi_steepness=12.,
                    fermi_scale=1.1, hardness=0.4829, charge_width=3.378, dipole_width=2.369)
    options = dict(atoms_bohr=sites, probe_bohr=[[0., 0., 8.], [1., 2., 7.]],
                   material=material, optical_constants=[[350., .1, 1.4], [370., .12, 1.6]],
                   polarization=[[1., 1j, 1.], [1j, 1., 0.]], return_response=True)
    sphere = dict(model="sphere", center_bohr=[0., 0., 0.], radius_bohr=2.,
                  lmax=3, quadrature_order=12)
    ellipsoid = dict(model="epoc_ellipsoid", center_bohr=[0., 0., 0.],
                     semiaxes_bohr=[2., 1.8, 2.2], rotation=np.eye(3),
                     lmax=3, quadrature_order=12)
    for core in (None, sphere, ellipsoid):
        direct = omega_fqfmu_fields([355., 366.], **options, core=core, solver="direct")
        action = omega_fqfmu_fields([355., 366.], **options, core=core, solver="matrix_free")
        for field in ("fields", "charge", "dipoles", "extinction_bohr2"):
            np.testing.assert_allclose(getattr(action, field), getattr(direct, field),
                                       rtol=2e-8, atol=2e-10)


def test_published_profiles_retain_the_original_material_parameters():
    from matrix_trinity.omega_fqfmu import published_material
    ag=published_material('Ag');au=published_material('Au')
    assert ag['tau']==1633.608 and au['tau']==318.018
    assert ag['charge_width']==3.378 and au['dipole_width']==3.071
    ag['area']=0.
    assert published_material('Ag')['area']==9.61
