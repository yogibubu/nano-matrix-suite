"""Validate sparse coherent root supports using completed molecular moments."""
import argparse
import json
from pathlib import Path
import socket
import time
import numpy as np
from threadpoolctl import threadpool_limits
from requalify_cascade import atomic,sha,save
from run_selected_window_cascade import projected_rates
from compare_selected_window_cascades import compare_arrays
from replay_verified_cascade import propagate,profile
from matrix_trinity.coherent_state_support import compact_root_columns,path_kernel_bounds


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cascade','roots','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--norm-tolerances',type=float,nargs='+',default=[0.,.01,.001,.0001])
    args=p.parse_args()
    if socket.gethostname()!=args.compute_host or args.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    args.output.mkdir(parents=True,exist_ok=True)
    certificate=json.loads((args.cascade/'report.json').read_text())
    if not certificate['all_selected_pairs_known']:raise ValueError('Complete selected primitive reference required')
    inputs=json.loads((args.cascade/'inputs.json').read_text())
    for path,digest in inputs['files'].items():
        # Reconstruction uses the saved amplitudes, roots and rates, not the
        # historical orchestration script. Operator and molecular data stay
        # immutable; the zero-budget replay below checks the reconstruction.
        if Path(path).name=='run_selected_window_cascade.py':continue
        if sha(Path(path))!=digest:raise ValueError('Saved selected scientific inputs changed')
    paths=[args.roots,args.cascade/'report.json',args.cascade/'cascade.npz',Path(__file__)]
    fixed={str(path):sha(path) for path in paths}
    with np.load(args.roots) as z:
        if str(z['reference_identity'])!=certificate['reference_identity']:raise ValueError('Different reference')
        keys=sorted(int(k.removeprefix('original_indices_')) for k in z.files if k.startswith('original_indices_'))
        ids=np.unique(np.concatenate([z[f'original_indices_{k}'] for k in keys]));lookup={int(v):i for i,v in enumerate(ids)}
        roots=sum(len(z[f'energies_cm_{k}']) for k in keys)
        c=np.zeros((len(ids),roots),complex);energy=np.empty(roots);offset=0
        for k in keys:
            v=z[f'coefficients_{k}'];rows=[lookup[int(i)] for i in z[f'original_indices_{k}']]
            c[np.ix_(rows,np.arange(offset,offset+v.shape[1]))]=v
            energy[offset:offset+v.shape[1]]=z[f'energies_cm_{k}'];offset+=v.shape[1]
    order=np.argsort(energy);c=c[:,order];energy=energy[order]
    with np.load(args.cascade/'cascade.npz') as z:baseline={k:z[k] for k in z.files}
    np.testing.assert_allclose(energy,baseline['energies_cm'],rtol=0,atol=1e-9)
    d=np.zeros((6,len(ids),len(ids)),complex)
    for path in sorted((args.cascade/'bare_parts').glob('part_*.npz')):
        with np.load(path) as z:
            if str(z['identity'])!=certificate['reference_identity']:raise ValueError('Changed primitive identity')
            pp=z['pairs'];m=z['orders'].sum(axis=1)
            for (a,b),value in zip(pp,m):
                i,j=lookup[int(a)],lookup[int(b)];d[:,j,i]=value;d[:,i,j]=value.conj()
    reports=[]
    edges=np.arange(0.,float(energy.max())+21.,10.)
    for tolerance in args.norm_tolerances:
        started=time.monotonic();sparse,summary=compact_root_columns(c,tolerance)
        active=np.unique(sparse.indices);s=sparse[active,:]
        reduced=d[:,active,:][:,:,active]
        rates=projected_rates(energy,s,reduced)
        if tolerance==0:
            np.testing.assert_allclose(rates,baseline['rates_s_inverse'],rtol=2e-10,atol=1e-12)
        acquired={j:(np.flatnonzero(energy<energy[j]),rates[:,energy<energy[j],j]) for j in range(roots)}
        result=propagate(energy,baseline['initial_population'],acquired,edges)
        approximate=dict(energies_cm=energy,initial_population=baseline['initial_population'],
            grid_cm=baseline['grid_cm'],rates_s_inverse=rates,
            photon_profiles=profile(result['line_gaps_cm'],result['line_flow'],baseline['grid_cm']))
        comparison=compare_arrays(baseline,approximate)
        for m in range(2):
            comparison['models'][m]['photon_yield_relative_change']=result['summary'][m]['resolved_photons_per_preparation']/certificate['summary'][m]['resolved_photons_per_preparation']-1
            comparison['models'][m]['mean_terminal_time_relative_change']=result['summary'][m]['mean_time_until_terminal_or_unresolved_s']/certificate['summary'][m]['mean_time_until_terminal_or_unresolved_s']-1
        gram=s.conj().T@s;gram.setdiag(gram.diagonal()-1);gram.eliminate_zeros()
        item=dict(**summary,active_occupations=len(active),full_selected_occupations=len(ids),
            upper_triangular_pair_ratio=len(active)*(len(active)+1)/(len(ids)*(len(ids)+1)),
            maximum_orthogonality_error=float(abs(gram.data).max(initial=0.)),
            comparison=comparison,path_bounds=path_kernel_bounds(baseline['rates_s_inverse'],rates,baseline['visits']),
            cascade_summary=result['summary'],elapsed_s=time.monotonic()-started)
        reports.append(item)
        save(args.output/f'tolerance_{tolerance:g}.npz',**approximate)
        atomic(args.output/'progress.json',item);print(json.dumps(item),flush=True)
    for path,digest in fixed.items():
        if sha(Path(path))!=digest:raise ValueError('Validation inputs changed')
    atomic(args.output/'report.json',dict(reference_identity=certificate['reference_identity'],
        initial_window_cm=certificate['window_cm'],inputs=fixed,controls=reports,
        scope='Numerical coefficient compression at a fixed molecular effective operator; not electronic or virtual-partition validation'))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
