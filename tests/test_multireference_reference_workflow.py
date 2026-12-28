"""Frozen native reference preparation and host authorization precede solves."""
import pytest
from matrix_qm.multireference_reference_workflow import prepare_native_reference_input,run_multireference_reference_workflow


def test_reference_preparation_changes_only_the_explicit_state_footer(tmp_path):
    template=tmp_path/'old.gjf';body='H 0 0 0\nH 0 0 .7\n\n1 0\nBASIS\n\n'
    template.write_text('#p OLD\n\ntitle\n\n0 1\n'+body+'0.5 0.5\n\n')
    output=tmp_path/'new.gjf';kwargs=dict(old_state_weights=[.5,.5],route='#p CAS(2,3)/Gen',state_weights=[1/3]*3,
        initial_checkpoint='initial.chk',threads=8,memory_gb=128,link_substitutions={})
    prepare_native_reference_input(template,output,**kwargs)
    result=output.read_text();assert result.split('\n0 1\n')[1].startswith(body)
    assert result.rstrip().endswith('0.33333333333333331 0.33333333333333331 0.33333333333333331')
    kwargs['route']='#p DIFFERENT'
    with pytest.raises(ValueError,match='never rewrite'):prepare_native_reference_input(template,output,**kwargs)
    with pytest.raises(RuntimeError,match='authorized'):
        run_multireference_reference_workflow(dict(schema='matrix.qm.multireference_reference_request.v1',authorized_host='not-this-host'))


def test_reference_protocol_is_registered_at_the_keymaker_entrypoint():
    from matrix_core import resolve_keymaker_protocol
    from matrix_gui.keymaker_cli import build_parser
    protocol=resolve_keymaker_protocol('qm-multireference-reference.v1')
    assert protocol.owner_api=='matrix_qm.multireference_reference_workflow'
    assert protocol.action=='run_multireference_reference_workflow'
    args=build_parser().parse_args(['--mc-reference','request.json','--mc-reference-output','result.json'])
    assert str(args.mc_reference)=='request.json'


def test_native_admission_and_execution_share_the_same_exact_local_host(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from matrix_core import build_calculation_launch_plan,require_calculation_launch_authorization
    from matrix_qm.multireference_embedding_workflow import _native
    import matrix_gaussian.jobs as jobs
    (tmp_path/'gauin.gjf').write_text('#p HF/STO-3G\n\nwater replay\n\n0 1\nH 0 0 0\nH 0 0 .7\n\n')
    monkeypatch.setattr('os.getloadavg',lambda:(0.,0.,0.))
    def execute(folder,*,executable,input_path,resources,launch_authorization,env):
        plan=build_calculation_launch_plan(backend='Gaussian',workdir=folder,input_path=input_path,
            command=(executable,str(input_path)),resources=resources)
        require_calculation_launch_authorization(plan,launch_authorization)
        (folder/'gauin.log').write_text('Normal termination of Gaussian DV\n')
        return SimpleNamespace(exit_code=0)
    monkeypatch.setattr(jobs,'run_gaussian_job',execute)
    request=dict(authorized_host='FQDN-CASE-DIFFERS-FROM-PLATFORM-NODE',threads_per_job=1,
        executable='gaussian-qualification-only',authorization='unit test; no electronic execution',
        resource_guard=dict(free_memory_reserve_gb=0,maximum_load_fraction=1.))
    _native(tmp_path,request,1)


def test_native_continuation_does_not_reproject_completed_orbitals(tmp_path):
    import numpy as np
    from matrix_qm.multireference_reference_workflow import preserve_native_resume_seed
    source=tmp_path/'current.chk';source.write_bytes(bytes(range(256)))
    target=tmp_path/'resume.chk'
    audit=preserve_native_resume_seed(source,target,metric=np.diag([2.,3.]),
        coefficients=np.diag(1/np.sqrt([2.,3.])))
    assert target.read_bytes()==source.read_bytes()
    assert audit['native_checkpoint_preserved_bitwise']
    assert not audit['parent_active_space_reprojected']
    with pytest.raises(ValueError,match='orthogonality'):
        preserve_native_resume_seed(source,target,metric=np.eye(2),coefficients=np.eye(2)*2)


def test_native_continuation_reads_intermediate_restart_record():
    from matrix_qm.multireference_reference_workflow import native_continuation_route
    route='#p CAS(4,3,NRoot=3,FullDiag,Conver=8,MaxCycles=16)/Gen Guess=Read ExtraLink=L608'
    corrected=native_continuation_route(route)
    assert corrected==route.replace('Guess=Read','Guess=Restart')
    assert native_continuation_route(corrected)==corrected
    for invalid in [route.replace('Guess=Read',''),route+' Guess=Read',route.replace('Guess=Read','Guess=(Read,Alter)')]:
        with pytest.raises(ValueError,match='one plain'):
            native_continuation_route(invalid)
