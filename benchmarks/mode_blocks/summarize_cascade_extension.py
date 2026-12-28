"""Validate and summarize a cumulative, selected-pair cascade extension."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from verify_cascade_probabilities import load_acquired, load_bare_properties, reference_columns, evaluate
from replay_verified_cascade import propagate, profile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','reference-export','extension'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();r=a.extension;reference=np.load(a.inputs/'reference.npz');e=reference['energies_cm']
    old,_=load_acquired(a.inputs,reference);acquired=dict(old);paths=[]
    for path in sorted(r.glob('source_*/resolved_source.npz')):
        with np.load(path) as z:
            source=int(z['source']);lower=z['lower'].copy();rates=z['rates'].copy()
            if str(z['coordinate_id'])!=str(reference['identity']):raise ValueError('added rate identity mismatch')
        if source in old:raise ValueError('previously acquired rate overwritten')
        np.testing.assert_array_equal(lower,np.flatnonzero(e<e[source]))
        if rates.shape!=(2,len(lower)) or np.any(rates<0) or not np.all(np.isfinite(rates)):
            raise ValueError('complete finite downward source column required')
        acquired[source]=(lower,rates);paths.append(path)
    bare,_,_=load_bare_properties(a.inputs,reference)
    extra_path=r/'bare_additions.npz';extra=np.load(extra_path)
    if str(extra['identity'])!=str(reference['identity']):raise ValueError('new bare property identity mismatch')
    for (i,j),orders in zip(extra['pairs'],extra['orders_au']):
        value=orders.sum(axis=0)
        if max(abs(value.imag))>1e-13:raise ValueError('real-field canonical convention mismatch')
        if np.all(np.isfinite(bare[:,i,j])):raise ValueError('previous bare pair needlessly reacquired')
        bare[:,i,j]=bare[:,j,i]=value.real
    check,_=evaluate(reference_columns(reference),e,bare,acquired)
    if check['missing_transition_rows'] or check['verified_sources']!=len(acquired) or max(check['maximum_rate_L1'])>1e-9:
        raise ValueError('extended columns fail complex-property replay')
    with np.load(a.reference_export) as z:initial=z['initial_population'];edges=z['frequency_edges_cm']
    before=propagate(e,initial,old,edges);after=propagate(e,initial,acquired,edges)
    saved=np.load(r/'cascade.npz')
    for name in ('frontier','terminal','photon_yields','emitted_energy_histogram_cm'):
        np.testing.assert_allclose(after[name],saved[name],atol=1e-12,rtol=1e-12)
    acquisition=json.loads((r/'report.json').read_text());history=acquisition['history']
    q=np.array([x['unresolved_probability'] for x in history])
    if np.max(np.diff(q,axis=0))>1e-12:raise ValueError('unresolved probability increased')
    grid=np.linspace(2800.,3400.,2401);ch_before=profile(before['line_gaps_cm'],before['line_flow'],grid)
    ch_after=profile(after['line_gaps_cm'],after['line_flow'],grid)
    oldq=before['frontier'].sum(axis=1);newq=after['frontier'].sum(axis=1)
    summary=dict(starting_sources=len(old),final_sources=len(acquired),added_sources=len(paths),
        verified_transitions=sum(len(x[0]) for x in acquired.values()),
        added_downward_transitions=sum(len(acquired[s][0]) for s in set(acquired)-set(old)),
        original_residual=oldq.tolist(),new_residual=newq.tolist(),relative_residual_reduction=(1-newq/oldq).tolist(),
        new_bare_pairs=len(extra['pairs']),all_new_source_columns_verified=True,
        rate_replay_maximum_relative_L1=check['maximum_rate_L1'],native_validation=acquisition['native_validation'],
        CH_profile_relative_L1=(np.trapezoid(abs(ch_after-ch_before),grid,axis=1)/np.trapezoid(ch_before,grid,axis=1)).tolist(),
        before=before['summary'],after=after['summary'],native_stage_seconds=acquisition['seconds'],
        target_residual=acquisition.get('target_residual',.001),
        target_reached=bool(max(newq)<=acquisition.get('target_residual',.001)),
        stopping_reason=acquisition['status'],
        new_electronic_jobs=0,old_acquired_columns_preserved=True,
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (a.inputs/'reference.npz',a.inputs/'acquired_rates.npz',a.inputs/'bare_properties.npz',extra_path,a.reference_export,Path(__file__),*paths)})
    (r/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    (r/'column_replay.json').write_text(json.dumps(check,indent=2)+'\n')
    np.savez_compressed(r/'comparison.npz',sources=np.array([x['sources'] for x in history]),residual=q,
        frequency_edges_cm=edges,old_photons=before['photon_yields'],new_photons=after['photon_yields'],
        grid_cm=grid,old_CH=ch_before,new_CH=ch_after)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    for m,name in enumerate(('M+E','M')):ax.plot([x['sources'] for x in history],100*q[:,m],label=name)
    ax.set_xlabel('Complete acquired source columns');ax.set_ylabel('Unresolved first-hit probability / %');ax.legend(frameon=False);fig.tight_layout()
    fig.savefig(r/'residual_reduction.png',dpi=180);fig.savefig(r/'residual_reduction.pdf');plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(7,5),sharex=True)
    for m,ax in enumerate(axes):
        centers=(edges[1:]+edges[:-1])/2
        ax.plot(centers,before['photon_yields'][m],color='black',lw=1.,label='306 sources')
        ax.plot(centers,after['photon_yields'][m],color='#b85222',lw=1.,ls='--',label=f'{len(acquired)} sources')
        ax.set_ylabel(f"{'M+E' if m==0 else 'M'} photons / bin")
    axes[0].legend(frameon=False);axes[-1].set_xlabel('Wavenumber / cm$^{-1}$');fig.tight_layout()
    fig.savefig(r/'resolved_spectrum.png',dpi=180);fig.savefig(r/'resolved_spectrum.pdf');plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k!='input_sha256'},indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
