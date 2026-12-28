"""External scalar screening is reusable only for its immutable input field."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))


def test_reuse_preserves_packets_and_rejects_changed_input(tmp_path):
    from extend_resonant_support import reuse_external_screening,sha
    field=tmp_path/'field.npz';np.savez(field,frequencies=[100.,200.])
    source=tmp_path/'screening';(source/'external').mkdir(parents=True)
    (source/'inputs.json').write_text(json.dumps(dict(files={str(field.resolve()):sha(field)})))
    (source/'external_audit.json').write_text(json.dumps(dict(complete=True)))
    packet=source/'external/part_000000000.npz'
    np.savez(packet,pairs=[[0,1]],values=[.4],numerators=[[.2,.3]])
    before=packet.read_bytes();target=tmp_path/'new/external'
    fixed=reuse_external_screening(source,target,[field])
    assert (target/packet.name).read_bytes()==before and packet.read_bytes()==before
    assert fixed[str(packet.resolve())]==sha(packet)
    assert (target/packet.name).stat().st_ino==packet.stat().st_ino
    reuse_external_screening(source,target,[field])
    np.savez(field,frequencies=[100.,201.])
    with pytest.raises(ValueError,match='input differs'):reuse_external_screening(source,target,[field])
    assert packet.read_bytes()==before


def test_partial_screening_is_not_accepted(tmp_path):
    from extend_resonant_support import reuse_external_screening
    source=tmp_path/'screening';source.mkdir()
    (source/'inputs.json').write_text(json.dumps(dict(files={})))
    (source/'external_audit.json').write_text(json.dumps(dict(complete=False)))
    with pytest.raises(ValueError,match='Completed external screening required'):
        reuse_external_screening(source,tmp_path/'target',[])
