"""A compute-host handoff retains complete files and suspends only their owner."""
import signal
import pytest
from resume_reference_refresh import preserve_completed_parts,suspend_predecessor


def test_completed_files_are_shared_and_resume_rejects_changed_data(tmp_path):
    source=tmp_path/'source';target=tmp_path/'target';source.mkdir()
    complete=source/'part_00000000.npz';complete.write_bytes(b'complete')
    (source/'part_00000001.pending.npz').write_bytes(b'interrupted')
    assert preserve_completed_parts(source,target)==1
    assert (target/complete.name).stat().st_ino==complete.stat().st_ino
    assert preserve_completed_parts(source,target)==1
    assert not (target/'part_00000001.pending.npz').exists()
    (target/complete.name).unlink();(target/complete.name).write_bytes(b'different')
    with pytest.raises(ValueError,match='differs'):preserve_completed_parts(source,target)
    assert complete.read_bytes()==b'complete'


def test_only_matching_case_and_checkpoint_owner_can_be_suspended(tmp_path,monkeypatch):
    proc=tmp_path/'proc';pid=123;(proc/str(pid)).mkdir(parents=True)
    case=tmp_path/'case';output=tmp_path/'old-output'
    (proc/str(pid)/'cmdline').write_bytes(('python\0runner\0--case\0'+str(case)+'\0--output\0'+str(output)+'\0').encode())
    (proc/str(pid)/'stat').write_text('123 (python) T 0')
    sent=[];monkeypatch.setattr('resume_reference_refresh.os.kill',lambda p,s:sent.append((p,s)))
    with pytest.raises(ValueError,match='case/output'):
        suspend_predecessor(pid,case,tmp_path/'another-output',proc_root=proc)
    assert not sent
    args=suspend_predecessor(pid,case,output,proc_root=proc)
    assert '--case' in args and sent==[(pid,signal.SIGSTOP)]


def test_missing_completed_checkpoints_are_rejected(tmp_path):
    with pytest.raises(ValueError,match='Completed moment'):
        preserve_completed_parts(tmp_path/'absent',tmp_path/'target')
