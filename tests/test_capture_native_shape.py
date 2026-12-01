import numpy as np
import pytest
from matrix_zaff.interfragment_inverse_power import InterfragmentInversePower


def test_native_factorization_has_one_minimum_on_the_whole_positive_axis():
    for minimum in (1.2,2.4,4.8):
        field=InterfragmentInversePower.single_well(((0,1),),(0,),[minimum],
            [[.002,.003,.004]],provenance='independent shape identity')
        assert field.radial_shape_certificate()['passed']
        assert field.radial_shape_certificate()['groups'][0]['positive_stationary_count']==1
        e,g,h=field.cartesian_jet(np.array([[0.,0.,0.],[minimum,0.,0.]]))
        assert abs(g).max()<1e-10
        assert h[3,3]>0 and e<0
        np.testing.assert_allclose(field.radial_shape_certificate()['groups'][0]['stationary_distances_angstrom'],[minimum],rtol=1e-8)
        for radius in (minimum*.01,minimum*.4,minimum*2,minimum*100):
            _,gradient,_=field.cartesian_jet(np.array([[0.,0.,0.],[radius,0.,0.]]))
            assert gradient[3]*(radius-minimum)>0


def test_positive_core_alone_does_not_prevent_extra_radial_wells():
    # dV/dx=x*(x-.2)*(x-.5)*(x-2)*(x+5/9): its x^2 term
    # vanishes, so this is exactly the 4/6/10/12 catalog.
    from numpy.polynomial import Polynomial
    q=Polynomial.fromroots([.2,.5,2.,-5/9])
    assert abs(q.coef[2])<1e-12
    field=InterfragmentInversePower(((0,1),),(0,),
        [[q.coef[0]/2,q.coef[1]/3,q.coef[3]/5,q.coef[4]/6]],provenance='multiple-well regression')
    assert field.coefficients_hartree[0,-1]>0
    assert not field.radial_shape_certificate()['passed']
    assert field.radial_shape_certificate()['groups'][0]['positive_stationary_count']==3


def test_invalid_shape_amplitudes_are_rejected():
    with pytest.raises(ValueError,match='positive finite'):
        InterfragmentInversePower.single_well(((0,1),),(0,),[2.],[[.001,-.01,.002]],provenance='invalid')


def test_legacy_compensated_fit_cannot_be_used_as_a_native_production_field(tmp_path):
    import json
    from matrix_kinetics.vrc_workflow import load_electronic_capture_interaction
    path=tmp_path/'legacy.json'
    path.write_text(json.dumps(dict(schema='matrix.zaff.vrc-electronic-fit.v1',report=dict(qualified=True))))
    with pytest.raises(ValueError,match='legacy free-coefficient'):
        load_electronic_capture_interaction(path)


def test_shape_constrained_fit_recovers_a_native_field_without_excluded_targets():
    from matrix_architect.capture_native_fit import fit_single_well_interfragment
    source=InterfragmentInversePower.single_well(((0,1),),(0,),[2.3],
        [[.001,.002,.0003]],provenance='synthetic native source')
    xyz=np.array([[[0.,0.,0.],[r,0.,0.]]for r in (1.7,2.,2.4,2.8,3.3,4.,5.)])
    e=source(xyz);g=np.array([source.cartesian_jet(x)[1]for x in xyz])
    frames=np.broadcast_to(np.eye(6),(len(xyz),6,6))
    kwargs=dict(pairs=((0,1),),pair_groups=(0,),minimum_distances_angstrom=[2.4],
        validation_indices=np.array([5,6]),gradient_directions=frames,provenance='native recovery')
    model,report=fit_single_well_interfragment(xyz,e,g,**kwargs)
    assert report['qualified'] and report['radial_shape']['passed']
    np.testing.assert_allclose(model(xyz),e,atol=1e-8)
    changed_e=e.copy();changed_e[5:]+=1
    changed_g=g.copy();changed_g[5:]+=1
    other,other_report=fit_single_well_interfragment(xyz,changed_e,changed_g,**kwargs)
    np.testing.assert_array_equal(model.coefficients_hartree,other.coefficients_hartree)
    assert not other_report['qualified']


def test_native_loader_rechecks_parameters_instead_of_trusting_saved_labels(tmp_path):
    import json
    from matrix_kinetics.vrc_workflow import load_electronic_capture_interaction
    from matrix_zaff.fragment_dipole import FragmentDipoleInteraction
    xyz=np.array([[0.,0.,0.],[2.3,0.,0.]])
    dipole=FragmentDipoleInteraction(np.array([-1.,1.]),np.zeros((2,2)),(1.,1.),'zero permanent dipoles')
    field=InterfragmentInversePower.single_well(((0,1),),(0,),[2.3],[[.001,.002,.0003]],provenance='native loader')
    record=dict(schema='matrix.zaff.vrc-electronic-fit.v2',report=dict(qualified=True),
                pair=field.to_dict(),dipole=dipole.to_dict())
    path=tmp_path/'native.json';path.write_text(json.dumps(record))
    np.testing.assert_allclose(load_electronic_capture_interaction(path)(xyz[None]),field(xyz[None]))
    record['radial_correction']={}
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='additive corrections'):
        load_electronic_capture_interaction(path)
    del record['radial_correction']
    record['pair']['coefficients_hartree'][0][0]=1.
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='radial shape'):
        load_electronic_capture_interaction(path)
