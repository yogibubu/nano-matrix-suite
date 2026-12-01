"""A qualified force packet cannot be reused for a different source record."""
import hashlib,json,socket
from matrix_pyscf.reference_replay import replay_reference
import pytest


def test_cache_binds_both_sources_and_job(tmp_path):
    source=tmp_path/'source.json'; source.write_text('{}')
    checkpoint=tmp_path/'source.chk'; checkpoint.write_bytes(b'immutable checkpoint')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    job=dict(id='fixed',source_result=str(source),source_checkpoint=str(checkpoint),
             result_sha256=sha(source),checkpoint_sha256=sha(checkpoint),role='validation')
    out=tmp_path/'replay';out.mkdir()
    stage=dict(converged=True,orbital_gradient_norm=1e-8,
               endpoint_energy_change_hartree=1e-12,endpoint_force_change_hartree_per_bohr=1e-9)
    proof=dict(schema='matrix.pyscf.reference_force_precision.v1',qualified=True,
               energy_tolerance_hartree=1e-8,force_tolerance_hartree_per_bohr=1e-6,
               stages=[stage,stage])
    result=dict(result=dict(reference_force_precision=proof),replay_job=job,
                source_result_sha256=job['result_sha256'],source_checkpoint_sha256=job['checkpoint_sha256'])
    path=out/'result.json';path.write_text(json.dumps(result))
    assert replay_reference(job,out,compute_host=socket.getfqdn())==result
    for key in ('source_result_sha256','source_checkpoint_sha256','replay_job'):
        broken=dict(result);broken[key]='different';path.write_text(json.dumps(broken))
        with pytest.raises(ValueError,match='not force-qualified'):
            replay_reference(job,out,compute_host=socket.getfqdn())
