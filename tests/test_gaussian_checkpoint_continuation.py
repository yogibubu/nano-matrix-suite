"""A handoff preserves native files and never stops another job or newer state."""
import shutil
import signal
import pytest
from matrix_gaussian.checkpoint_continuation import snapshot_native_checkpoint,stop_only_if_snapshot_is_current


def test_terminal_checkpoint_preserves_files_without_signals(tmp_path,monkeypatch):
    import matrix_gaussian.checkpoint_continuation as owner
    job=tmp_path/'job';job.mkdir()
    for name in ('state.chk','state.rwf'):(job/name).write_bytes(b'preserved')
    (job/'gauin.gjf').write_text('#p HF/STO-3G\n\ntest\n\n0 1\nH 0 0 0\nH 0 0 .7\n\n')
    (job/'gauin.log').write_text('ITN= 60 MaxIt= 60\nError termination\n')
    monkeypatch.setattr(owner.socket,'getfqdn',lambda:'verified-compute')
    monkeypatch.setattr(owner.subprocess,'check_output',lambda *args,**kw:'')
    monkeypatch.setattr(owner.subprocess,'run',lambda args,**kw:shutil.copyfile(args[-2],args[-1]))
    signals=[];monkeypatch.setattr(owner.os,'kill',lambda *args:signals.append(args))
    record=snapshot_native_checkpoint(job,None,tmp_path/'snapshot',authorized_host='verified-compute')
    assert record['last_completed_iteration']==60 and record['active_pid'] is None
    assert stop_only_if_snapshot_is_current(record,successor_input=job/'gauin.gjf',authorized_host='verified-compute')
    assert not signals
    monkeypatch.setattr(owner.subprocess,'check_output',lambda *args,**kw:f'/backend/l510.exe {job}/state.chk')
    with pytest.raises(RuntimeError,match='still owns'):
        snapshot_native_checkpoint(job,None,tmp_path/'bad',authorized_host='verified-compute')
    monkeypatch.setattr(owner.subprocess,'check_output',lambda *args,**kw:'')
    (job/'gauin.log').write_text('still running')
    with pytest.raises(RuntimeError,match='terminal Gaussian log'):
        snapshot_native_checkpoint(job,None,tmp_path/'bad2',authorized_host='verified-compute')


def test_process_guard_resolves_host_path_aliases_and_rejects_sibling(tmp_path,monkeypatch):
    import matrix_gaussian.checkpoint_continuation as owner
    home=tmp_path/'local-home';home.mkdir()
    alias=tmp_path/'home';alias.symlink_to(home,target_is_directory=True)
    job=home/'job';job.mkdir()
    monkeypatch.setattr(owner.socket,'getfqdn',lambda:'verified-compute')
    command=f'/backend/l510.exe {alias}/job/scratch/native.int'
    monkeypatch.setattr(owner.subprocess,'check_output',lambda args,**kw:
        command if args[-1]=='command=' else 'R')
    assert owner._job_process(job,123,'verified-compute')==command
    command=f'/backend/l510.exe {alias}/job-other/scratch/native.int'
    with pytest.raises(RuntimeError,match='does not belong'):
        owner._job_process(job,123,'verified-compute')


def test_snapshot_and_handoff_preserve_all_files_and_reject_newer_checkpoint(tmp_path,monkeypatch):
    import matrix_gaussian.checkpoint_continuation as owner
    job=tmp_path/'job';job.mkdir()
    for name in ('state.chk','state.rwf'):(job/name).write_bytes(bytes(range(256)))
    (job/'gauin.gjf').write_text('#p HF/STO-3G\n\ntest\n\n0 1\nH 0 0 0\nH 0 0 .7\n\n')
    (job/'gauin.log').write_text(' ITN= 12 MaxIt= 60 E= -1\n')
    monkeypatch.setattr(owner.socket,'getfqdn',lambda:'verified-compute')
    monkeypatch.setattr(owner.subprocess,'check_output',lambda args,**kw:
        str(job)+'/scratch/native.exe' if args[-1]=='command=' else 'R')
    monkeypatch.setattr(owner.subprocess,'run',lambda args,**kw:shutil.copyfile(args[-2],args[-1]))
    signals=[];monkeypatch.setattr(owner.os,'kill',lambda pid,sig:signals.append((pid,sig)))
    record=snapshot_native_checkpoint(job,123,tmp_path/'snapshot',authorized_host='verified-compute')
    assert record['last_completed_iteration']==12
    assert signals==[(123,signal.SIGSTOP),(123,signal.SIGCONT)]
    assert (tmp_path/'snapshot/state.chk').read_bytes()==(job/'state.chk').read_bytes()
    (job/'state.chk').write_bytes(b'new accepted orbital step')
    assert not stop_only_if_snapshot_is_current(record,successor_input=job/'gauin.gjf',authorized_host='verified-compute')
    assert not any(sig==signal.SIGTERM for _,sig in signals)
    (job/'state.chk').write_bytes(bytes(range(256)))
    assert stop_only_if_snapshot_is_current(record,successor_input=job/'gauin.gjf',authorized_host='verified-compute')
    assert signals[-2:]==[(123,signal.SIGTERM),(123,signal.SIGCONT)]
    with pytest.raises(RuntimeError,match='does not belong'):
        snapshot_native_checkpoint(tmp_path/'other',123,tmp_path/'bad',authorized_host='verified-compute')


def test_intermediate_record_qualifies_exact_coefficients_and_rejects_missing(tmp_path,monkeypatch):
    import numpy as np
    import matrix_gaussian.checkpoint_continuation as owner
    checkpoint=tmp_path/'state.chk';checkpoint.write_bytes(b'preserved native checkpoint')
    header=[2,2,1,1,1]+[0]*11
    coefficients=np.asarray([1.,-0.,.2,1.],dtype=np.float64)
    words=header+[0]*4+list(coefficients.view(np.uint64))+[0,0]
    dump=' Dump of file   634 length %d (read left to right):\n'%len(words)
    dump+=' '.join(format(int(x),'X') for x in words)
    def run(args,**kw):Path(args[-2]).write_text(dump)
    from pathlib import Path
    monkeypatch.setattr(owner.subprocess,'run',run)
    audit=owner.qualify_native_restart_checkpoint(checkpoint,tmp_path/'record.hex',rwfdump_executable='rwfdump')
    assert audit['record_number']==634 and audit['nmo']==2
    assert audit['intermediate_mo_sha256']==owner.hashlib.sha256(coefficients.tobytes()).hexdigest()
    assert checkpoint.read_bytes()==b'preserved native checkpoint'
    dump=' File 634 does not exist.\n'
    with pytest.raises(ValueError,match='lacks intermediate'):
        owner.qualify_native_restart_checkpoint(checkpoint,tmp_path/'absent.hex',rwfdump_executable='rwfdump')


def test_explicit_orphan_snapshot_remains_incomplete_and_requires_no_producer(tmp_path,monkeypatch):
    import matrix_gaussian.checkpoint_continuation as owner
    job=tmp_path/'job';job.mkdir()
    for name in ('state.chk','state.rwf'):(job/name).write_bytes(b'preserved after kernel interruption')
    (job/'gauin.gjf').write_text('#p HF/STO-3G\n\ntest\n\n0 1\nH 0 0 0\nH 0 0 .7\n\n')
    (job/'gauin.log').write_text('interrupted within native response')
    monkeypatch.setattr(owner.socket,'getfqdn',lambda:'verified-compute')
    monkeypatch.setattr(owner.subprocess,'check_output',lambda *args,**kw:'')
    monkeypatch.setattr(owner.subprocess,'run',lambda args,**kw:shutil.copyfile(args[-2],args[-1]))
    record=snapshot_native_checkpoint(job,None,tmp_path/'snapshot',authorized_host='verified-compute',allow_incomplete_orphan=True)
    assert record['allow_incomplete_orphan'] and record['last_completed_iteration']==0
    assert (job/'gauin.log').read_text()=='interrupted within native response'
    assert stop_only_if_snapshot_is_current(record,successor_input=job/'gauin.gjf',authorized_host='verified-compute')
    monkeypatch.setattr(owner.subprocess,'check_output',lambda *args,**kw:f'/backend/l510.exe {job}/state.chk')
    with pytest.raises(RuntimeError,match='still owns'):
        snapshot_native_checkpoint(job,None,tmp_path/'bad',authorized_host='verified-compute',allow_incomplete_orphan=True)
