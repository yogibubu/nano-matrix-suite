"""Join qualified sampling stages without changing molecular operators."""
from pathlib import Path
import argparse,hashlib,json,platform,shutil


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('low-source','high-source','qualification','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--lower-extension',type=Path)
    p.add_argument('--compute-host',required=True);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    sources=[a.low_source,a.high_source];requests=[json.loads((s/'request.json').read_text()) for s in sources]
    for key in ('input_sha256','continuation_sha256','packet_quanta'):
        if requests[0].get(key)!=requests[1].get(key):raise ValueError('sampling stages differ in molecular operators: '+key)
    if not json.loads(a.qualification.read_text())['qualified']:raise ValueError('workspace equivalence gate failed')
    reports=[json.loads((s/'report.json').read_text()) for s in sources]
    if sorted(r['energy_cm'] for r in reports[1]['records'])!=[42000.,53000.]:raise ValueError('both independent UV evaluation stages required')
    extra=[]
    if a.lower_extension:
        sources.append(a.lower_extension)
        requests.append(json.loads((a.lower_extension/'request.json').read_text()))
        for key in ('input_sha256','continuation_sha256','packet_quanta'):
            if requests[0].get(key)!=requests[-1].get(key):raise ValueError('lower extension differs in molecular operators: '+key)
        reports.append(json.loads((a.lower_extension/'report.json').read_text()))
        extra=[r['energy_cm'] for r in reports[-1]['records']]
        if len(extra)!=len(set(extra)) or not extra or not all(0<e<10000 for e in extra):raise ValueError('invalid lower extension energy grid')
    expected=sorted([0.,10000.,20000.,30000.,42000.,53000.]+extra);records=[];provenance={}
    a.output.mkdir(parents=True,exist_ok=True)
    for energy in expected:
        index=2 if energy in extra else int(energy>=42000);source=sources[index]
        record=next(r for r in reports[index]['records'] if r['energy_cm']==energy)
        old=source/f'E{energy:g}';new=a.output/old.name;new.mkdir(exist_ok=True)
        names=['profiles.npz']+(['packet_0000.npz'] if energy==0 else [])
        for name in names:
            source_file=old/name;provenance[str(source_file)]=sha(source_file);shutil.copy2(source_file,new/name)
        records.append(record)
    identity={key:requests[0].get(key) for key in ('input_sha256','continuation_sha256','packet_quanta')}
    identity.update(constituent_request_sha256={str(s/'request.json'):sha(s/'request.json') for s in sources},
        constituent_report_sha256={str(s/'report.json'):sha(s/'report.json') for s in sources},
        workspace_qualification_sha256=sha(a.qualification),copied_profile_sha256=provenance)
    (a.output/'request.json').write_text(json.dumps(identity,indent=2)+'\n')
    result=dict(host=platform.node(),records=records,source_stages=list(map(str,sources)),
        seconds=sum(r['seconds'] for r in reports),elapsed_scope='Sum of complete source runs, including the high-energy pilot; not new acquisition time',
        scope='Same field, metric and continued operators; low-energy profiles retained and UV profiles replaced by independent adaptive evaluation.')
    (a.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
