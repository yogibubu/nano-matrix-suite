"""Complete a selected-root window with the full saved effective dipole.

All selected bare pairs are either exact structural zeros or explicitly
evaluated with the unchanged native field. The default retains the virtual-partner
guard; fixed-reference diagnostics retain all finite terms and reject poles. Completed
packets survive interruption. This does not replace transition convergence
between independently tightened selected spaces.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import inspect
from pathlib import Path
import socket
import time

import numpy as np
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits
from prepare_cascade_case import load_field
from requalify_cascade import atomic, save, sha, result_from_reference
from exact_property_selection import ExactPropertySelection
from extend_cached_cascade import native_pair_batches
from replay_verified_cascade import propagate, profile
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2


def projected_rates(energies, coefficients, dipoles):
    """Coherent Hermitian transport, with probabilities formed only afterwards."""
    amplitudes = np.array([coefficients.conj().T @ d @ coefficients for d in dipoles])
    gaps = energies[None, :]-energies[:, None]
    rates = EINSTEIN_PER_CM3_AU2*np.maximum(gaps, 0.)[None, :, :]**3 * np.sum(
        abs(amplitudes.reshape(2, 3, len(energies), len(energies)))**2, axis=1)
    return rates


def check_root_orthogonality(coefficients):
    """Reject invalid root bases while allowing sparse eigensolver roundoff.

    This is a numerical validity check, independent of the eigenpair residual
    and observable convergence tolerances. Amplitudes are never modified.
    """
    gram=coefficients.conj().T@coefficients
    error=float(np.max(abs(gram-np.eye(gram.shape[0])),initial=0.))
    if not np.isfinite(error) or error>1e-8:
        raise ValueError('Saved roots are not orthonormal within numerical tolerance')
    return error



def validate_support_reuse(previous, current_policy):
    """Accepted primitives are reusable; a disabled guard cannot certify one."""
    prior_policy=previous.get('virtual_support_policy','guarded')
    if prior_policy not in ('guarded','fixed-reference'):
        raise ValueError('Unknown reused moment support controls')
    if prior_policy=='guarded' and previous.get('support_wave_limit')!=.3:
        raise ValueError('Unknown reused guarded coefficient limit')
    if current_policy=='guarded' and prior_policy!='guarded':
        raise ValueError('Fixed-reference packets require guarded re-evaluation')


def validate_reused_science(previous, path, digest):
    """An immutable native implementation may move between code snapshots."""
    expected=previous.get(str(path.resolve()))
    if path.name=='native_resonant_property.py':
        candidates=[value for name,value in previous.items() if Path(name).name==path.name]
        if len(candidates)==1:expected=candidates[0]
    if expected!=digest:
        raise ValueError('Reused selected moments have different scientific inputs')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('case','model','roots','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--compute-host',required=True)
    parser.add_argument('--window-cm',type=float,nargs=2,required=True)
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--maximum-workspace-mib',type=float,default=512.)
    parser.add_argument('--reuse-parts',type=Path,
        help='Reuse atomic selected-moment packets for the identical field and full partition')
    parser.add_argument('--virtual-support-policy',choices=('guarded','fixed-reference'),default='guarded',
        help='Fixed-reference is a convergence diagnostic, not support certification')
    args=parser.parse_args()
    support_limit=.3 if args.virtual_support_policy=='guarded' else np.inf
    if socket.gethostname()!=args.compute_host or args.compute_host!='oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    if args.workers<1 or not 0<=args.window_cm[0]<args.window_cm[1]:
        raise ValueError('Positive workers and ordered nonnegative window required')
    args.output.mkdir(exist_ok=True,parents=True)
    lock=(args.output/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.monotonic()
    def status(phase,**extra):
        atomic(args.output/'status.json',dict(phase=phase,elapsed_s=time.monotonic()-started,**extra))
    report_path=args.roots.with_name(args.roots.name.replace('.roots.npz','.json'))
    certificate=json.loads(report_path.read_text())
    if not certificate.get('adaptive',{}).get('converged'):
        raise ValueError('Qualified selected eigenpairs required')
    if certificate['ceiling_cm']<args.window_cm[1]:
        raise ValueError('Selected root ceiling does not cover the preparation')
    science_paths=[args.case/'field.npz',args.case/'dipole.npz',args.model/'reference.npz',
                   Path(inspect.getfile(NativeResonantProperty)),Path(__file__)]
    fixed={str(p.resolve()):sha(p) for p in (*science_paths,args.roots,report_path)}
    config=dict(files=fixed,window_cm=args.window_cm,support_wave_limit=.3 if np.isfinite(support_limit) else None,
                virtual_support_policy=args.virtual_support_policy)
    if (args.output/'inputs.json').exists():
        if json.loads((args.output/'inputs.json').read_text())!=config:
            raise ValueError('Selected cascade inputs changed')
    else:atomic(args.output/'inputs.json',config)
    if (args.output/'report.json').exists():
        print((args.output/'report.json').read_text(),flush=True);return
    status('preparing-full-partition')
    with np.load(args.model/'reference.npz') as ref,np.load(args.roots) as roots:
        identity=str(ref['identity'])
        if str(roots['reference_identity'])!=identity:raise ValueError('Selected root identity differs')
        occupations=ref['states']
        keys=sorted((int(k.removeprefix('original_indices_')) for k in roots.files
                     if k.startswith('original_indices_')))
        ids=np.unique(np.concatenate([roots[f'original_indices_{k}'] for k in keys]))
        count=sum(len(roots[f'energies_cm_{k}']) for k in keys)
        if count!=certificate['adaptive']['targeted_roots']:
            raise ValueError('Selected archive does not contain every certified targeted root')
        expected=int(np.count_nonzero((ref['energies_cm']>=-1e-9)&(ref['energies_cm']<=certificate['ceiling_cm'])))
        if count!=expected:
            raise ValueError('Selected root inventory differs from the full reference window')
        workspace=16*6*len(ids)**2+32*len(ids)*count+16*6*count**2
        if workspace>args.maximum_workspace_mib*1024**2:
            raise MemoryError('Selected local dipole block exceeds workspace budget')
        lookup={int(i):j for j,i in enumerate(ids)}
        coefficients=np.zeros((len(ids),count),complex);energies=np.empty(count);offset=0
        for k in keys:
            rows=np.array([lookup[int(i)] for i in roots[f'original_indices_{k}']]);c=roots[f'coefficients_{k}']
            coefficients[np.ix_(rows,np.arange(offset,offset+c.shape[1]))]=c
            energies[offset:offset+c.shape[1]]=roots[f'energies_cm_{k}'];offset+=c.shape[1]
        order=np.argsort(energies);energies=energies[order];coefficients=coefficients[:,order]
        orthogonality_error=check_root_orthogonality(coefficients)
        field=load_field(args.case)
        with np.load(args.case/'field.npz') as z:
            if 'quartic_coverage' in z:
                from dataclasses import replace
                field=replace(field,quartic_coverage=str(z['quartic_coverage']))
        with np.load(args.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
        derivatives=SonicPropertyDerivatives(np.r_[d1,d1],np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
        provider=NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,derivatives,
            modalized=_modalize_sonic_field(field),support_wave_limit=support_limit,maximum_work=10**9,
            moment_cache_bytes=0,field_cache_bytes=128*1024**2,structural_cache_bytes=128*1024**2)
    selection=ExactPropertySelection(occupations,provider)
    left,right=np.triu_indices(len(ids));pairs=np.column_stack((ids[left],ids[right]))
    dipoles=np.zeros((6,len(ids),len(ids)),complex)
    known=selection.zeros(pairs);structural_zeros=int(known.sum())
    keys_numeric=pairs[:,0]*len(occupations)+pairs[:,1]
    journal=args.output/'bare_parts';journal.mkdir(exist_ok=True)
    def accept(pp,orders):
        code=pp[:,0]*len(occupations)+pp[:,1]
        take=np.searchsorted(keys_numeric,code)
        if np.any(take>=len(pairs)) or not np.array_equal(pairs[take],pp):
            raise ValueError('Saved pair outside selected space')
        values=orders.sum(axis=1)
        for pair,value in zip(pp,values):
            i,j=(lookup[int(v)] for v in pair)
            dipoles[:,j,i]=value;dipoles[:,i,j]=value.conj()
        known[take]=True
    parts=sorted(p for p in journal.glob('part_*.npz') if p.stem[5:].isdigit())
    for p in parts:
        with np.load(p) as z:
            if str(z['identity'])!=identity:raise ValueError('Selected pair identity changed')
            accept(z['pairs'],z['orders'])
    part=max((int(p.stem[5:]) for p in parts),default=-1)+1
    if args.reuse_parts is not None:
        previous=json.loads((args.reuse_parts/'inputs.json').read_text())
        validate_support_reuse(previous,args.virtual_support_policy)
        # The limit only rejects evaluations; every accepted finite primitive
        # value is identical. Scientific hashes below must still match.
        atomic(args.output/'reused_support_policy.json',dict(
            source=str(args.reuse_parts),previous=previous.get('virtual_support_policy','guarded'),
            current=args.virtual_support_policy,finite_operator_unchanged=True))
        for path in science_paths:
            # Driver-level root-inventory checks can change independently of
            # the primitive field and NativeResonantProperty contractions.
            if path==Path(__file__):continue
            validate_reused_science(previous['files'],path,fixed[str(path.resolve())])
        for path in sorted((args.reuse_parts/'bare_parts').glob('part_*.npz')):
            digest=sha(path)
            with np.load(path) as z:
                if str(z['identity'])!=identity:raise ValueError('Reused moment identity differs')
                pp=z['pairs'];keep=np.isin(pp[:,0],ids)&np.isin(pp[:,1],ids)
                if not np.any(keep):continue
                pp=pp[keep];orders=z['orders'][keep]
            take=np.searchsorted(keys_numeric,pp[:,0]*len(occupations)+pp[:,1]);fresh=~known[take]
            if np.any(fresh):
                save(journal/f'part_{part:08d}.npz',identity=identity,pairs=pp[fresh],orders=orders[fresh])
                part+=1;accept(pp[fresh],orders[fresh])
            if sha(path)!=digest:raise ValueError('Reused moment part changed')
    missing=pairs[~known]
    status('acquiring-selected-moments',occupations=len(ids),roots=count,
           required_pairs=len(pairs),structural_zeros=structural_zeros,remaining_pairs=len(missing))
    try:
        # Compile and check any cold factory correction before worker calls.
        if len(missing):
            p=missing[:1];provider.moments(occupations[p[:,0]],occupations[p[:,1]])
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for pp,orders in native_pair_batches(provider,occupations,missing,pool,args.workers,
                    completion_order=True,batch_size=32,collect_support_requests=True):
                save(journal/f'part_{part:08d}.npz',identity=identity,pairs=pp,orders=orders)
                part+=1;accept(pp,orders)
                status('acquiring-selected-moments',occupations=len(ids),roots=count,
                       required_pairs=len(pairs),structural_zeros=structural_zeros,
                       remaining_pairs=int((~known).sum()))
    except ValueError as error:
        if error.args and error.args[0]=='resonant support required':
            records=getattr(error,'support_requests',None)
            if records is None:
                _,n,shift,re,im,gap=error.args
                records=[dict(occupations=[n.tolist(),(n+shift).tolist()],numerator_cm=[re,im],gap_cm=gap)]
            atomic(args.output/'required_support.json',dict(records=records,
                pairs=[r['occupations'] for r in records],occupations=[n for r in records for n in r['occupations']]))
            status('additional-support-required',completed_pairs_preserved=True)
        raise
    if not known.all():raise ValueError('Incomplete selected moment inventory')
    np.testing.assert_allclose(dipoles,dipoles.conj().transpose(0,2,1),atol=1e-11,rtol=0)
    rates=projected_rates(energies,coefficients,dipoles)
    acquired={s:(np.flatnonzero(energies<energies[s]),rates[:,energies<energies[s],s]) for s in range(count)}
    initial=((energies>=args.window_cm[0])&(energies<args.window_cm[1])).astype(float)
    if not initial.any():raise ValueError('Empty selected preparation window')
    initial/=initial.sum();edges=np.arange(0.,args.window_cm[1]+11.,10.)
    result=propagate(energies,initial,acquired,edges)
    # Independent triangular absorbing-chain solve checks rewards and waits.
    checks=[]
    for m in range(2):
        gamma=rates[m].sum(axis=0);p=np.divide(rates[m],gamma[None,:],out=np.zeros_like(rates[m]),where=gamma[None,:]>0)
        np.testing.assert_array_equal(np.tril(p),0.)
        visits=solve_triangular(np.eye(count)-p,initial,lower=False)
        emitting=gamma>0
        photons=float(visits[emitting].sum());wait=float(np.sum(visits[emitting]/gamma[emitting]))
        np.testing.assert_allclose([photons,wait],[result['summary'][m]['resolved_photons_per_preparation'],
            result['summary'][m]['mean_time_until_terminal_or_unresolved_s']],rtol=1e-10,atol=1e-10)
        checks.append(dict(photons=photons,mean_first_terminal_time_s=wait))
    grid=np.arange(0.,args.window_cm[1]+1.,1.)
    spectrum=profile(result['line_gaps_cm'],result['line_flow'],grid)
    save(args.output/'cascade.npz',energies_cm=energies,initial_population=initial,
         rates_s_inverse=rates,grid_cm=grid,photon_profiles=spectrum,
         **{k:v for k,v in result.items() if k!='summary'})
    for p,digest in fixed.items():
        if sha(Path(p))!=digest:raise ValueError('Scientific input changed during selected cascade')
    report=dict(reference_identity=identity,selected_occupations=len(ids),roots=count,
        maximum_root_orthogonality_error=orthogonality_error,root_orthogonality_tolerance=1e-8,
        initial_states=int(np.count_nonzero(initial)),window_cm=args.window_cm,
        summary=result['summary'],independent_chain_checks=checks,
        all_selected_pairs_known=True,full_saved_property_partition_retained=True,
        transition_space_convergence_qualified=False,virtual_support_policy=args.virtual_support_policy,
        virtual_support_qualified=args.virtual_support_policy=='guarded',elapsed_s=time.monotonic()-started,
        scope='Complete selected finite cascade; separately tighten selected states to qualify observables')
    atomic(args.output/'report.json',report);status('selected-finite-cascade-complete')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
