"""Prepare immutable finite sensitivity inputs from existing geometries only."""
import argparse
import hashlib
import json
from pathlib import Path
import socket


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('specification',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--expected-host',required=True)
    args=parser.parse_args()
    if socket.getfqdn()!=args.expected_host:
        raise RuntimeError('Compute host identity mismatch')
    spec=json.loads(args.specification.read_text())
    if spec.get('schema')!='vibronic.functional-sensitivity.spec.v1':
        raise ValueError('Explicit finite sensitivity specification required')
    jobs=spec['jobs']
    if len(jobs)!=spec['new_electronic_job_budget'] or not jobs:
        raise ValueError('The fixed job budget must equal the explicit input count')
    names=[job['name'] for job in jobs]
    if len(set(names))!=len(names) or any(Path(n).name!=n or n in ('.','..') for n in names):
        raise ValueError('Unique simple job names required')
    if args.output.exists():
        raise ValueError('Preserve existing proposal; select a new output directory')
    args.output.mkdir(parents=True)
    files=[]
    for job in jobs:
        source=Path(job['source'])
        if digest(source)!=job['source_sha256']:
            raise ValueError('Source geometry identity changed')
        if job['source_format']=='gaussian_input':
            text=source.read_text()
            lines=text.splitlines()
            start=next(i for i,line in enumerate(lines) if line.lstrip().startswith('#'))
            end=next(i for i in range(start+1,len(lines)) if not lines[i].strip())
            body='\n'.join(lines[end:]).lstrip('\n')
            body=body[body.index('\n\n')+2:]
            # body starts at charge/multiplicity; all geometry coordinates retained.
        elif job['source_format']=='gaussian_fchk':
            from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data
            field=read_gaussian_vibronic_data(source)
            body=f"{job['charge']} {job['multiplicity']}\n"+'\n'.join(
                f'{int(z)} '+' '.join(f'{x:.14f}' for x in row*.529177210903)
                for z,row in zip(field['atomic_numbers'],field['coordinates_bohr']))+'\n'
        else:
            raise ValueError('Unsupported source geometry format')
        route=job['route']
        if not route.startswith('#p ') or '\n' in route:
            raise ValueError('One explicit Gaussian route line required')
        name=job['name'];target=args.output/(name+'.gjf')
        target.write_text(f'%chk={name}.chk\n%mem=128GB\n%nprocshared=32\n{route}\n\nFinite functional sensitivity: {name}\n\n{body.rstrip()}\n\n')
        files.append(dict(file=target.name,sha256=digest(target),route=route,
                          source=str(source),source_sha256=job['source_sha256'],
                          case=job['case'],role=job['role'],metadata=job.get('metadata',{})))
    proposal=dict(schema='vibronic.functional-sensitivity.proposal.v1',
        status='proposed-awaiting-explicit-keyword-and-budget-approval',
        host=socket.getfqdn(),protocol='dvr-sparse-analytic-fit.v1',
        new_electronic_job_budget=len(files),threads_per_job=32,memory_gb_per_job=128,
        maximum_concurrent_jobs=2,files=files,
        design=spec['design'],specification_sha256=digest(args.specification),
        electronic_jobs_launched=0)
    (args.output/'proposal.json').write_text(json.dumps(proposal,indent=2)+'\n')
    print(json.dumps(proposal,indent=2),flush=True)


if __name__=='__main__':
    main()
