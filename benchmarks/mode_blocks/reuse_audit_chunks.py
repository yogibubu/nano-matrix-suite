"""Transfer completed audit chunks only for identical immutable science inputs."""
from collections import Counter
from pathlib import Path
import json,os
from requalify_cascade import sha


def import_checked_chunks(previous,output,context):
    previous=Path(previous);output=Path(output)
    old=json.loads((previous/'inputs.json').read_text())
    for key in ('samples','support_wave_limit','absolute_tolerance_au','relative_tolerance'):
        if old[key]!=context[key]:raise ValueError('Audit controls differ; checked chunks cannot be reused')
    excluded={'verify_supported_journal.py','check_property_batch.py','reuse_audit_chunks.py'}
    def science(files):return Counter((Path(k).name,v) for k,v in files.items() if Path(k).name not in excluded)
    if science(old['files'])!=science(context['files']):raise ValueError('Science inputs or journal inventory differ; checked chunks cannot be reused')
    for path,digest in old['files'].items():
        if sha(Path(path))!=digest:raise ValueError('Previous audit input changed')
    count=0
    for source in sorted(previous.glob('checked_*.json')):
        record=json.loads(source.read_text())
        if not isinstance(record.get('checked'),int) or not 0<record['checked']<=512:raise ValueError('Invalid checked chunk')
        target=output/source.name
        if target.exists():
            if target.read_bytes()!=source.read_bytes():raise ValueError('Checked chunk differs')
        else:os.link(source,target)
        count+=1
    return count
