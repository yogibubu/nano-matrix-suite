"""Independent controls remain bound to one frozen model and coordinate."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from matrix_architect.lanthanide_qualification import (
    BOHR_TO_ANGSTROM as B, model_fingerprint, qualify_lanthanide_radial_channel,
)


def _panel():
    offsets=np.array([0.,-.005,.005,-.12,.12]);r=(2.+offsets)/B
    xyz=np.zeros((5,2,3));xyz[:,1,0]=2.+offsets
    gradients=np.zeros_like(xyz);gradients[:,1,0]=.02+.6*r
    return dict(coordinates_angstrom=xyz.tolist(),energies_hartree=(5.+.02*r+.3*r*r).tolist(),
        gradients_hartree_per_bohr=gradients.tolist(),offsets_angstrom=offsets.tolist(),
        direction_dxyz_bohr_dR_bohr=[[0.,0.,0.],[1.,0.,0.]],center_index=0,minus_step_index=1,plus_step_index=2,
        selection_policy='FIXED_GEOMETRIC_DESIGN_NO_ZAFF_SELECTION',fit_points=0,
        electronic_converged=True,spin_state_accepted=True,source_fingerprints=['a'*64]*5)


def _evaluate(model,xyz,*,hessian=False):
    r=xyz[1,0]/B;scale=model.get('scale',1.)
    gradient=np.zeros(6);gradient[3]=scale*(.02+.6*r)
    matrix=np.zeros((6,6));matrix[3,3]=scale*.6
    return SimpleNamespace(energy_hartree=model.get('energy_offset',0.)+scale*(5.+.02*r+.3*r*r),
        gradient_hartree_per_bohr=gradient,hessian_hartree_per_bohr2=matrix if hessian else None)


def test_exact_radial_controls_align_only_constant_and_keep_model_immutable():
    model={'energy_offset':73.};original=deepcopy(model)
    report=qualify_lanthanide_radial_channel(model,_panel(),evaluator=_evaluate)
    assert report['passed'] and all(report['checks'].values())
    assert report['model_sha256']==model_fingerprint(model)
    assert not report['permits_guided_acquisition_or_capture']
    assert not report['global_lanthanide_qualification']
    assert model==original


def test_large_force_and_curvature_errors_fail_without_retuning_or_promoting():
    model={'scale':1.2};before=deepcopy(model)
    report=qualify_lanthanide_radial_channel(model,_panel(),evaluator=_evaluate)
    assert not report['passed']
    assert not report['checks']['projected_gradient']
    assert not report['checks']['radial_curvature']
    assert not report['checks']['relative_energy']
    assert model==before


def test_cm5_and_optional_eeq_artifacts_have_separate_evidence():
    cm5={};eeq={'zaff_gfnff_components':{'enabled':['eeq']}}
    a=qualify_lanthanide_radial_channel(cm5,_panel(),evaluator=_evaluate)
    b=qualify_lanthanide_radial_channel(eeq,_panel(),evaluator=_evaluate)
    assert a['profile']=='ZAFF_CM5';assert b['profile']=='ZAFF_WITH_EXPLICIT_GFNFF_EEQ'
    assert a['model_sha256']!=b['model_sha256']


@pytest.mark.parametrize('corruption',['asymmetric_step','outside_coordinate','fit_controls','missing_source','invalid_source','unconverged','spin','one_sided','nonfinite'])
def test_qualification_rejects_unqualified_reference(corruption):
    panel=_panel()
    if corruption=='asymmetric_step':panel['offsets_angstrom'][2]=.006
    elif corruption=='outside_coordinate':panel['coordinates_angstrom'][4][1][1]=.001
    elif corruption=='fit_controls':panel['fit_points']=1
    elif corruption=='missing_source':panel['source_fingerprints']=[]
    elif corruption=='invalid_source':panel['source_fingerprints'][2]='z'*64
    elif corruption=='unconverged':panel['electronic_converged']=False
    elif corruption=='spin':panel['spin_state_accepted']=False
    elif corruption=='one_sided':panel['offsets_angstrom'][3]=.1
    elif corruption=='nonfinite':panel['gradients_hartree_per_bohr'][0][0][0]=float('nan')
    with pytest.raises(ValueError):qualify_lanthanide_radial_channel({},panel,evaluator=_evaluate)


def test_mutating_evaluator_cannot_certify_an_artifact():
    def mutable(model,xyz,*,hessian=False):
        model['mutated']=True
        return _evaluate(model,xyz,hessian=hessian)
    with pytest.raises(RuntimeError,match='must not mutate'):
        qualify_lanthanide_radial_channel({},_panel(),evaluator=mutable)


def test_fitted_artifact_requires_disjoint_energy_force_and_curvature_controls():
    panel=_panel()
    for offset in [-.125,-.115,.115,.125]:
        r=(2.+offset)/B
        panel['offsets_angstrom'].append(offset)
        panel['coordinates_angstrom'].append([[0.,0.,0.],[2.+offset,0.,0.]])
        panel['energies_hartree'].append(5.+.02*r+.3*r*r)
        panel['gradients_hartree_per_bohr'].append([[0.,0.,0.],[.02+.6*r,0.,0.]])
        panel['source_fingerprints'].append('b'*64)
    panel['curvature_validation_stencils']=[[3,5,6],[4,7,8]]
    model={'lanthanide_parameter_refinement':{'training_indices':[0,1,2]}}
    report=qualify_lanthanide_radial_channel(model,panel,evaluator=_evaluate,validation_indices=[3,4,5,6,7,8])
    assert report['passed'];assert len(report['independent_curvature_controls'])==2
    with pytest.raises(ValueError,match='training observations'):
        qualify_lanthanide_radial_channel(model,panel,evaluator=_evaluate,validation_indices=[0,3,4,5,6,7,8])
    panel.pop('curvature_validation_stencils')
    with pytest.raises(ValueError,match='independent curvature'):
        qualify_lanthanide_radial_channel(model,panel,evaluator=_evaluate,validation_indices=[3,4,5,6,7,8])


def test_single_step_energy_gradient_hermite_curvature_is_exact_for_quartic():
    panel=_panel()
    def evaluate(model,xyz,*,hessian=False):
        x=(xyz[1,0]-2.)/B
        g=np.zeros(6);g[3]=.02+.6*x+.6*x*x+.4*x**3
        h=np.zeros((6,6));h[3,3]=.6+1.2*x+1.2*x*x
        return SimpleNamespace(energy_hartree=3.+.02*x+.3*x*x+.2*x**3+.1*x**4,
            gradient_hartree_per_bohr=g,hessian_hartree_per_bohr2=h if hessian else None)
    values=[evaluate({},np.asarray(x)) for x in panel['coordinates_angstrom']]
    panel['energies_hartree']=[v.energy_hartree for v in values]
    panel['gradients_hartree_per_bohr']=[v.gradient_hartree_per_bohr.reshape(2,3).tolist() for v in values]
    report=qualify_lanthanide_radial_channel({},panel,evaluator=evaluate,curvature_tolerance_hartree_per_bohr2=1e-9)
    assert report['passed']
    assert report['radial_curvature_error_hartree_per_bohr2']<1e-9
    control=report['independent_curvature_controls'][0]
    assert abs(control['centered_gradient_reference_hartree_per_bohr2']-.6)>1e-5
    assert report['finite_difference_step_angstrom']==pytest.approx(.005)
