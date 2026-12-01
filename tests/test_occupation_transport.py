import numpy as np
import pytest
from dataclasses import replace
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_trinity.occupation_transport import transport_quadratic_occupation_model,orthogonal_mode_transport


def source():return HDCPolynomialEnergy(1500.,np.array([900.,1300.]),np.array([[-10.,-3.],[-3.,-15.]]))


def test_reference_identity():
    a=source();w=np.array([1000.,1400.])
    b,d=transport_quadratic_occupation_model(a,w,w,np.eye(2),reference_electronic_cm=100.,local_electronic_cm=100.)
    n=np.array([[0,0],[1,0],[0,1],[2,1]])
    assert np.allclose(a.energies(n),b.energies(n),atol=1e-9,rtol=0)
    assert d['symplectic_error']<1e-12


@pytest.mark.parametrize('angle',[0.,.37,1.2])
def test_transport_against_independent_fock_matrix(angle):
    a=source();w0=np.array([1000.,1400.]);w=np.array([850.,1600.]);r=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    b,d=transport_quadratic_occupation_model(a,w0,w,r,reference_electronic_cm=100.,local_electronic_cm=250.)
    size=7;ann=np.diag(np.sqrt(np.arange(1,size)),1);eye=np.eye(size)
    operators=[np.kron(ann,eye),np.kron(eye,ann)]
    u,v=d['bogoliubov_U'],d['bogoliubov_V'];number=[]
    for i in range(2):
        bb=sum(u[i,j]*operators[j]+v[i,j]*operators[j].T for j in range(2));number.append(bb.T@bb)
    ident=np.eye(size*size);x=a.x_matrix_cm;k=x.copy();k[np.diag_indices(2)]*=2
    linear=a.fundamentals_cm-w0-np.diag(x)
    h=(a.zero_point_cm-100.-.5*w0.sum())*ident
    for i in range(2):
        h+=linear[i]*number[i]
        for j in range(2):h+=.5*k[i,j]*(number[i]@number[j])
    states=np.array([[0,0],[1,0],[0,1],[2,0],[1,2],[2,2]])
    reference=np.array([h[n[0]*size+n[1],n[0]*size+n[1]]+250.+(n+.5)@w for n in states])
    assert np.allclose(reference,b.energies(states),rtol=0,atol=1e-8)


def test_symmetric_degenerate_normal_form_is_rotation_invariant():
    w=np.array([1000.,1000.]);x=np.array([[-10.,-20.],[-20.,-10.]])
    a=HDCPolynomialEnergy(1000.,w,x);t=.8;r=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    b,_=transport_quadratic_occupation_model(a,w,w,r,reference_electronic_cm=0.,local_electronic_cm=0.)
    n=np.array([[0,0],[1,2],[2,2],[3,0]])
    assert np.allclose(a.energies(n),b.energies(n),atol=1e-8,rtol=0)


def test_frame_polar_factor_and_leakage():
    a=np.eye(3)[:,:2];b=np.array([[1.,0.],[0.,.8],[0.,.6]])
    r,d=orthogonal_mode_transport(a,b)
    assert np.allclose(r.T@r,np.eye(2))
    assert np.isclose(d['maximum_subspace_leakage'],.6)


def test_higher_occupation_terms_not_silently_discarded():
    a=replace(source(),y_tensor_cm=np.ones((2,2,2)))
    with pytest.raises(ValueError):transport_quadratic_occupation_model(a,[1000,1400],[1000,1400],np.eye(2),reference_electronic_cm=0,local_electronic_cm=0)


def test_displaced_quartic_cubic_is_exact_polynomial_derivative():
    from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
    from matrix_trinity.occupation_transport import project_displaced_quartic_field
    c=np.array([[[12.]]]);q=np.array([[[[30.]]]])
    a=SAMVPT2Field(np.array([1000.]),c,q,np.array([[[2.]]]),np.array([[[[4.]]]]))
    b=project_displaced_quartic_field(a,[900.],[[1.]],[[1.]],[.3])
    assert np.allclose(b.cubic_cm,21.)
    assert np.allclose(b.quartic_cm,30.)
    assert np.allclose(b.metric_first_cm,3.2)
    assert np.array_equal(b.frequencies_cm,[900.])


def test_endpoint_field_interpolation_preserves_anchors_and_harmonic_block():
    from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
    from matrix_trinity.occupation_transport import interpolate_transverse_fields
    a=SAMVPT2Field(np.array([1000.]),np.ones((1,1,1)),np.ones((1,1,1,1)))
    b=replace(a,cubic_cm=3*a.cubic_cm,quartic_cm=5*a.quartic_cm)
    assert np.allclose(interpolate_transverse_fields([a,b],[1.,0.]).cubic_cm,a.cubic_cm)
    middle=interpolate_transverse_fields([a,b],[.25,.75])
    assert np.allclose(middle.cubic_cm,2.5)
    assert np.allclose(middle.quartic_cm,4.)
    assert np.array_equal(middle.frequencies_cm,a.frequencies_cm)
    with pytest.raises(ValueError):interpolate_transverse_fields([a,b],[-.1,1.1])
    with pytest.raises(ValueError):interpolate_transverse_fields([a,replace(b,frequencies_cm=np.array([900.]))],[.5,.5])


def test_rectangular_projection_does_not_occupy_reaction_axis():
    from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
    from matrix_trinity.occupation_transport import project_displaced_quartic_field
    a=SAMVPT2Field(np.array([1200.,900.]),np.zeros((2,2,2)),np.ones((2,2,2,2)))
    projection=np.array([[0.],[1.]])
    b=project_displaced_quartic_field(a,[900.],projection,projection,[.2,0.])
    assert b.cubic_cm.shape==(1,1,1)
    assert np.isclose(b.cubic_cm.item(),.2)


def test_native_tensors_follow_the_physical_mode_sign_gauge():
    from matrix_trinity.occupation_transport import modal_sam_in_physical_frame,sonic_field_from_modal_sam
    from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    w=np.array([900.,1400.]);c=np.zeros((2,2,2));c[0,0,0]=30.;c[1,1,1]=-50.
    q=np.zeros((2,2,2,2));q[0,0,0,0]=20.;q[1,1,1,1]=40.
    g=np.zeros_like(c);g[0,0,0]=3.;g[1,1,1]=-4.
    sam=SAMVPT2Field(w,c,q,g,np.zeros_like(q));sonic=sonic_field_from_modal_sam(sam)
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    # Six Cartesian rows for two atoms, two independent model columns.
    basis=np.eye(6)[:,:2];source=basis/np.sqrt(w/scale)[None,:]
    signs=np.diag([-1.,1.]);target=basis@signs
    result,meta=modal_sam_in_physical_frame(sonic,source,np.ones(2),target,w)
    assert np.allclose(result.cubic_cm,np.einsum('ijk,ia,jb,kc->abc',c,signs,signs,signs))
    assert np.allclose(result.metric_first_cm,np.einsum('ijk,ia,jb,kc->abc',g,signs,signs,signs))
    assert meta['shared_modalization_for_tensors_and_frame']
