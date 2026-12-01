import numpy as np
from matrix_smith import write_sonic_build_sections_from_cartesian,build_gic_b_matrix
from matrix_smith.frozen_gic_realization import frozen_gic_realization
from matrix_smith.native_displacement import NativeInternalDisplacement


def test_realization_analytic_twojet_and_cache_identity(tmp_path):
    source=tmp_path/'water.xyz'
    source.write_text('3\nwater\nO 0 0 0\nH .76 .58 0\nH -.76 .58 0\n')
    definition=write_sonic_build_sections_from_cartesian(source,tmp_path/'water.xyzin',source_kind='xyz',symmetrize=True)
    xyz=np.asarray(definition.reference_coordinates_angstrom)
    mass=np.array([15.9949,1.0078,1.0078])
    b=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=xyz).rows)
    l=np.linalg.pinv(b)[:,:2]
    point=frozen_gic_realization(definition,xyz,mass,l,tmp_path/'cache')
    z=np.array([.01,-.015]);x,a,h=point(z);step=2e-5
    for i,d in enumerate(np.eye(2)*step):
        xp,ap,_=point(z+d);xm,am,_=point(z-d)
        np.testing.assert_allclose(a[:,i],(xp-xm).ravel()/(2*step),atol=2e-8)
        np.testing.assert_allclose(h[:,:,i],(ap-am)/(2*step),atol=2e-7)
    other=frozen_gic_realization(definition,xyz,mass,2*l,tmp_path/'cache')
    np.testing.assert_allclose(other(z)[0],point(2*z)[0],atol=1e-10)
    assert not np.allclose(other(z)[0],x)
    native=NativeInternalDisplacement(definition,xyz)
    values,jac,hess=native.value(x)
    for i,d in enumerate(np.eye(x.size)*step):
        plus= native.value(x+d.reshape(x.shape));minus=native.value(x-d.reshape(x.shape))
        np.testing.assert_allclose(jac[i],(plus[0]-minus[0])/(2*step),atol=2e-8)
        np.testing.assert_allclose(hess[:,i,:],(plus[1]-minus[1])/(2*step),atol=2e-7)
    np.testing.assert_allclose(native.value(xyz)[0],0.,atol=1e-14)
