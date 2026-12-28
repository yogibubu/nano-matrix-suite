"""Conservative exp/4/6 pair features and staged positive-amplitude fitting."""
import numpy as np
from matrix_engines.exppe_gaussian import ExpPEGaussianModel,BOHR_ANGSTROM
from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
from matrix_kinetics.capture_radial_linear import pair_radial_design,fit_radial_then_intermediate


def inputs():
    model=ExpPEGaussianModel(('O','H','N','H'),[0,0,1,1],[-.2,.2,-.1,.1],[.35]*4,
        [[0,2,0]],[.001],[3.],[12.],hardness_hartree=[1.]*4)
    mapped=MappedExpPEGaussianModel(model.atoms,(),model)
    x=np.array([[[0.,0.,0.],[0.,.9,0.],[r,.2,.3],[r,.7,1.]] for r in (2.8,3.1,3.7,4.8,6.8,3.4,4.2)])
    frames=np.broadcast_to(np.eye(12),(len(x),12,12)).copy()
    return mapped,x,frames


def test_pair_linear_features_match_scalar_field_and_its_forces():
    mapped,x,frames=inputs();b=1.3;amplitudes=np.array([.01,.004,.002])
    record=mapped.model.to_dict();record.update(radial_form='exp-4-6',epsilon_hartree=[amplitudes[0]],
        r_min_angstrom=[3.],alpha=[3*b],attraction4_hartree=[amplitudes[1]],attraction6_hartree=[amplitudes[2]])
    field=MappedExpPEGaussianModel(mapped.atoms,(),ExpPEGaussianModel.from_dict(record))
    zero=mapped.model.to_dict();zero['epsilon_hartree']=[0.]
    electrostatic=MappedExpPEGaussianModel(mapped.atoms,(),ExpPEGaussianModel.from_dict(zero))
    e,g,_,_=field.evaluate_arrays(x);e0,g0,_,_=electrostatic.evaluate_arrays(x)
    design=pair_radial_design(mapped,x,frames,b)
    prediction=design@amplitudes
    np.testing.assert_allclose(prediction[:,0],e-e0,atol=1.e-14,rtol=0)
    np.testing.assert_allclose(prediction[:,1:],(g-g0).reshape(len(x),-1),atol=1.e-14,rtol=0)
    h=1.e-5;plus=x.copy();minus=x.copy();plus[:,2,0]+=h;minus[:,2,0]-=h
    fd=(field(plus)-field(minus))/(2*h)*BOHR_ANGSTROM
    np.testing.assert_allclose(fd,g[:,2,0],atol=1.e-9,rtol=0)
    restored=MappedExpPEGaussianModel.from_dict(field.to_dict())
    assert restored.potential_id==field.potential_id
    np.testing.assert_array_equal(restored(x),e)


def test_radial_then_intermediate_fit_preserves_training_roles(monkeypatch):
    import matrix_kinetics.capture_radial_linear as owner
    native=owner.lsq_linear;calls=[]
    def one_rejected_candidate(*args,**kwargs):
        result=native(*args,**kwargs)
        if not calls:
            result.success=False;result.status=0;result.message='controlled failed-candidate check'
        calls.append(True)
        return result
    monkeypatch.setattr(owner,'lsq_linear',one_rejected_candidate)
    mapped,x,frames=inputs();b=1.3
    record=mapped.model.to_dict();record['epsilon_hartree']=[0.]
    electrostatic=MappedExpPEGaussianModel(mapped.atoms,(),ExpPEGaussianModel.from_dict(record))
    e,g,_,_=electrostatic.evaluate_arrays(x)
    y=np.column_stack((e,g.reshape(len(x),-1)))+pair_radial_design(mapped,x,frames,b)@np.array([.01,.004,.002])
    model,report=fit_radial_then_intermediate(mapped,x,frames,y,
        radial_indices=np.arange(5),source_roles=['qm_training']*len(x))
    assert report['radial_fit']['converged'] and report['intermediate_fit']['converged']
    assert report['training_energy_max']<1.e-4 and report['training_gradient_max']<1.e-4
    assert not report['controls_used']
    assert not report['exponent_search'][0]['converged']
    import pytest
    with pytest.raises(ValueError,match='QM training'):
        fit_radial_then_intermediate(mapped,x,frames,y,radial_indices=np.arange(5),
                                    source_roles=['qm_validation']*len(x))
