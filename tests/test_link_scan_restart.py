"""Physical covariance and checkpoint precedence of general LINK scan seeds."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from matrix_link.scan_restart import reuse_scan_bfgs_hessian,accepted_scan_checkpoint
from matrix_link.scan import PointEvaluationResult,write_point_result
from matrix_trinity.promoted_esalc import promoted_out_of_plane_definition,transport_frozen_esalc_definition
from test_promoted_esalc import reference


def seed(tmp_path):
    definition,masses,direction=reference(tmp_path)
    definition,audit=promoted_out_of_plane_definition(definition,direction,masses)
    xyz=np.asarray(definition.reference_coordinates_angstrom)+.4*direction.reshape(-1,3)/np.sqrt(masses)[:,None]
    labels=audit['transverse_labels'];n=len(labels)
    rng=np.random.default_rng(42);a=rng.normal(size=(n,n));h=a.T@a+np.eye(n)
    p=tmp_path/'optimizer_hessian.json'
    p.write_text(json.dumps(dict(schema='matrix.link.optimizer.hessian.v1',labels=labels,
        hessian=h.tolist(),coordinates_angstrom=xyz.tolist(),source='accepted-BFGS')))
    return definition,masses,xyz,labels,h,p


def test_reuse_preserves_accumulated_matrix_under_a_rigid_input_pose(tmp_path):
    definition,masses,xyz,labels,h,path=seed(tmp_path)
    rotation=Rotation.from_rotvec([.13,-.08,.24]).as_matrix();shift=np.array([.2,-.4,.7])
    moved,_=transport_frozen_esalc_definition(definition,xyz,xyz@rotation+shift,masses)
    result,proof=reuse_scan_bfgs_hessian(path,SimpleNamespace(labels=labels,sonic_definition=definition),
        SimpleNamespace(labels=labels,sonic_definition=moved),rotation=rotation,translation_angstrom=shift)
    np.testing.assert_allclose(result,h,atol=1e-14)
    assert proof['status']=='PASS' and proof['new_QM']==0
    assert proof['covector_rotation_error']<1e-10
    # Copying the matrix while forgetting the frozen covector's pose is unsafe.
    with pytest.raises(ValueError,match='coordinates or covectors changed'):
        reuse_scan_bfgs_hessian(path,SimpleNamespace(labels=labels,sonic_definition=definition),
            SimpleNamespace(labels=labels,sonic_definition=moved))


def test_changed_scalar_basis_or_active_labels_cannot_silently_reset_the_seed(tmp_path):
    definition,masses,xyz,labels,h,path=seed(tmp_path)
    model=SimpleNamespace(labels=labels,sonic_definition=definition)
    with pytest.raises(ValueError,match='labels differ'):
        reuse_scan_bfgs_hessian(path,model,SimpleNamespace(labels=labels[::-1],sonic_definition=definition))
    g=definition.gics[0];changed=replace(definition,gics=(replace(g,name='different'),)+definition.gics[1:])
    with pytest.raises(ValueError,match='scalar GIC combinations'):
        reuse_scan_bfgs_hessian(path,model,SimpleNamespace(labels=labels,sonic_definition=changed))


def test_accepted_checkpoint_ignores_a_more_recent_rejected_geometry(tmp_path):
    definition,masses,xyz,labels,h,path=seed(tmp_path)
    points=tmp_path/'points';points.mkdir();checkpoint=tmp_path/'saved.chk';checkpoint.write_bytes(b'preserved')
    for i,coords in enumerate([xyz,xyz+.01]):
        result=PointEvaluationResult(point_index=i,displacement=0.,energy_hartree=-1.,
            backend_coordinates_angstrom=coords,gradient_hartree_per_bohr=np.ones(xyz.size)*.001,
            execution=dict(restart_artifact=str(checkpoint)))
        write_point_result(points/f'eval_{i:05d}.json',result)
    picked=accepted_scan_checkpoint(tmp_path)
    assert picked['result_path'].endswith('eval_00000.json')
    checkpoint.unlink()
    with pytest.raises(FileNotFoundError,match='electronic checkpoint is missing'):
        accepted_scan_checkpoint(tmp_path)


def test_protocol_is_link_owned_and_is_available_from_both_command_interfaces():
    from matrix_core import resolve_keymaker_protocol
    from matrix_gui.keymaker_cli import build_parser
    p=resolve_keymaker_protocol('link-relaxed-scan-hessian-continuation.v1')
    assert p.owner_api=='matrix_link.scan_restart'
    args=build_parser().parse_args(['--relaxed-scan-continuation','request.json','--scan-continuation-output','out.json'])
    assert str(args.relaxed_scan_continuation)=='request.json'


def test_legacy_seed_repair_retains_secants_and_rejects_an_incomplete_history():
    from matrix_link.optimizer import OptimizerSettings,_update_hessian
    from matrix_link.scan_restart import repair_scan_bfgs_seed
    legacy=np.eye(2);inherited=np.array([[3.,.2],[.2,2.]])
    step=np.array([.03,.02]);dy=np.array([.05,.07]);settings=OptimizerSettings()
    archived,_=_update_hessian(legacy,step,dy,settings)
    expected,_=_update_hessian(inherited,step,dy,settings)
    secants=[dict(step=step.tolist(),gradient_change=dy.tolist())]
    actual,proof=repair_scan_bfgs_seed(inherited,archived,legacy,secants)
    np.testing.assert_allclose(actual,expected,atol=1e-14)
    assert proof['accepted_updates_retained']==1 and proof['new_QM']==0
    with pytest.raises(ValueError,match='does not reproduce'):
        repair_scan_bfgs_seed(inherited,archived+.1*np.eye(2),legacy,secants)


def test_curvilinear_seed_changes_only_the_scan_coordinate_and_preserves_bonds(tmp_path):
    from matrix_link.scan_restart import curvilinear_scan_seed
    from matrix_smith import evaluate_gic_values
    definition,masses,direction=reference(tmp_path)
    definition,audit=promoted_out_of_plane_definition(definition,direction,masses)
    xyz=np.asarray(definition.reference_coordinates_angstrom)
    values=np.asarray(evaluate_gic_values(definition,coordinates_angstrom=xyz))
    moved,proof=curvilinear_scan_seed(definition,xyz,audit['promoted_full_index'],.25)
    expected=values.copy();expected[audit['promoted_full_index']]=.25
    np.testing.assert_allclose(evaluate_gic_values(definition,coordinates_angstrom=moved),expected,atol=1e-8)
    assert proof['maximum_primitive_bond_length_change_angstrom']<1e-8
    assert proof['new_QM']==0 and proof['optimization_constraints_unchanged']
    # The corresponding straight normal displacement stretches C-H bonds.
    linear=xyz+.25*direction.reshape(-1,3)/np.sqrt(masses)[:,None]
    bond_drift=max(abs(np.linalg.norm(linear[int(p.atoms[0])-1]-linear[int(p.atoms[1])-1])
        -np.linalg.norm(xyz[int(p.atoms[0])-1]-xyz[int(p.atoms[1])-1]))
        for p in definition.primitives if p.function=='R')
    assert bond_drift>1e-4


def test_existing_failed_geometry_never_bypasses_oracle_validation(tmp_path,monkeypatch):
    import matrix_trinity.relaxed_dvr_path_workflow as workflow
    from types import SimpleNamespace
    root=tmp_path/'Q03';root.mkdir();(root/'source.xyz').write_text('existing failed input')
    (root/'source.xyzin').write_text('preserved validation failure')
    monkeypatch.setattr(workflow,'write_validation_section',lambda *a,**k:SimpleNamespace(status='FAIL'))
    ctx=dict(root=tmp_path,definition=None,raw={},audit={})
    with pytest.raises(RuntimeError,match='validation failed'):
        workflow._point(ctx,3,np.zeros((1,3)),tmp_path/'saved.chk')
    assert (root/'source.xyz').read_text()=='existing failed input'
    assert not (root/'seed.json').exists()
