"""Interleave prepared TD operator-bank executors and verify stage accounting."""
import argparse,hashlib,json,os,socket
from pathlib import Path
from statistics import median
import numpy as np
from matrix_core.process_timing import time_process


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',nargs='+',required=True);p.add_argument('--executable',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--expected-host',required=True);p.add_argument('--repeats',type=int,default=9)
    p.add_argument('--rtol',type=float,default=0.);p.add_argument('--atol',type=float,default=0.);a=p.parse_args()
    if not np.isfinite(a.rtol) or not np.isfinite(a.atol) or a.rtol<0 or a.atol<0:raise ValueError('Finite nonnegative numerical comparison tolerances required')
    if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
    cases=dict(item.split('=',1) for item in a.case)
    if a.repeats<3 or any(Path(k).name!=k for k in cases):raise ValueError('Simple case names and at least three repeats required')
    for source in cases.values():
        text=Path(source).read_text()
        if 'MATRIX_OPERATOR_BANK_V1' not in text or text.splitlines()[1].split()[0]!='TD':
            raise ValueError('Stage profiling requires prepared TD operator-bank input')
    a.output.mkdir(parents=True,exist_ok=True);records=[]
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for repeat in range(a.repeats):
        for name in (list(cases) if repeat%2==0 else list(reversed(cases))):
            for program in (('profiled','baseline') if repeat%2==0 else ('baseline','profiled')):
                executable=(a.executable if program=='profiled' else a.baseline).resolve();source=Path(cases[name]).resolve()
                folder=a.output.resolve()/name/(program+'-'+str(repeat+1));folder.mkdir(parents=True,exist_ok=True)
                identity=dict(input_sha256=sha(source),executable_sha256=sha(executable));target=folder/'measurement.json'
                if target.exists():
                    row=json.loads(target.read_text())
                    if row['identity']!=identity:raise ValueError('Resume identity mismatch')
                else:
                    with (folder/'console.txt').open('w') as stream:measured=time_process([str(executable),str(source),str(folder/'result')],cwd=folder,env=env,stdout=stream,timeout_seconds=180)
                    meta=json.loads((folder/'result-result.json').read_text());stages=meta.get('stage_seconds')
                    if stages is not None:
                        if min(stages.values())<0 or abs(sum(stages.values())-meta['seconds_including_input_and_spectral_export'])>1e-8:raise ValueError('Invalid stage accounting')
                    row=dict(case=name,program=program,repeat=repeat+1,identity=identity,wall_seconds=measured.wall_seconds,
                        load_average=os.getloadavg(),metadata=meta,profile_sha256=sha(folder/'result-spectrum.tsv'),correlation_sha256=sha(folder/'result-correlation.tsv'))
                    target.write_text(json.dumps(row,indent=2)+'\n')
                records.append(row)
    report=dict(host=socket.getfqdn(),threads=1,repeats=a.repeats,records=records,cases={})
    for name in cases:
        groups={program:[r for r in records if r['case']==name and r['program']==program] for program in ('baseline','profiled')}
        pa=a.output/name/'profiled-1/result-spectrum.tsv';pb=a.output/name/'baseline-1/result-spectrum.tsv';x=np.loadtxt(pa,skiprows=1);y=np.loadtxt(pb,skiprows=1)
        for group in groups.values():
            if len({r['profile_sha256'] for r in group})!=1 or len({r['correlation_sha256'] for r in group})!=1:raise ValueError('Nonreproducible repeated numerical output')
        np.testing.assert_array_equal(x[:,0],y[:,0])
        np.testing.assert_allclose(x[:,1:],y[:,1:],rtol=a.rtol,atol=a.atol)
        ca=np.loadtxt(pa.with_name('result-correlation.tsv'),skiprows=1);cb=np.loadtxt(pb.with_name('result-correlation.tsv'),skiprows=1)
        np.testing.assert_array_equal(ca[:,0],cb[:,0])
        np.testing.assert_allclose(ca[:,1:],cb[:,1:],rtol=a.rtol,atol=a.atol)
        stages={stage:median(r['metadata']['stage_seconds'][stage] for r in groups['profiled']) for stage in groups['profiled'][0]['metadata']['stage_seconds']}
        report['cases'][name]=dict(wall_medians={program:median(r['wall_seconds'] for r in rows) for program,rows in groups.items()},stage_medians_seconds=stages,
            spectra_numerically_identical=bool(np.array_equal(x,y)),correlations_byte_identical=sha(pa.with_name('result-correlation.tsv'))==sha(pb.with_name('result-correlation.tsv')),
            comparison_tolerances=dict(rtol=a.rtol,atol=a.atol),
            maximum_spectral_difference_relative_peak=float(np.max(abs(x[:,1:]-y[:,1:]))/max(np.max(abs(y[:,1:])),1e-300)),
            maximum_correlation_difference_relative_peak=float(np.max(abs(ca[:,1:]-cb[:,1:]))/max(np.max(abs(cb[:,1:])),1e-300)),
            correlation_speed_ratio=median(r['metadata']['stage_seconds']['correlation'] for r in groups['baseline'])/stages['correlation'],
            process_speed_ratio=median(r['wall_seconds'] for r in groups['baseline'])/median(r['wall_seconds'] for r in groups['profiled']))
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['cases'],indent=2),flush=True)


if __name__=='__main__':main()
