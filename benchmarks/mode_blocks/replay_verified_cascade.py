"""Rerun the accepted finite cooling cascade with verified grouped probabilities.

Unknown source columns remain absorbing first-hit boundaries. The full effective
property and saved preparation are reused. No electronic acquisition is run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from verify_cascade_probabilities import load_acquired, model_columns, reference_columns
from matrix_trinity.mode_blocks import VibrationalModePartition


def propagate(energies,initial,acquired,edges):
    visits=np.tile(initial,(2,1));frontier=np.zeros_like(visits);terminal=np.zeros_like(visits)
    photons=np.zeros((2,len(edges)-1));emitted=np.zeros_like(photons)
    mean_wait=np.zeros(2);line_source=[];line_lower=[];line_gaps=[];line_flow=[]
    for source in np.argsort(energies)[::-1]:
        if energies[source]<=1e-9:
            terminal[:,source]+=visits[:,source];continue
        if source not in acquired:
            frontier[:,source]=visits[:,source];continue
        lower,rates=acquired[source];gaps=energies[source]-energies[lower]
        if np.any(gaps<=0) or np.any(rates<0) or not np.all(np.isfinite(rates)):
            raise ValueError('finite downward source columns required')
        flows=np.zeros_like(rates)
        for m in range(2):
            total=rates[m].sum()
            if total<=0:
                terminal[m,source]+=visits[m,source];continue
            mean_wait[m]+=visits[m,source]/total
            flows[m]=visits[m,source]*rates[m]/total
            np.add.at(visits[m],lower,flows[m])
            photons[m]+=np.histogram(gaps,bins=edges,weights=flows[m])[0]
            emitted[m]+=np.histogram(gaps,bins=edges,weights=flows[m]*gaps)[0]
        line_source.extend([source]*len(lower));line_lower.extend(lower);line_gaps.extend(gaps);line_flow.append(flows)
    initial_energy=float(initial@energies);summary=[]
    for m,name in enumerate(('M+E','M')):
        remaining=float(frontier[m]@energies);dark=float(terminal[m]@energies);radiated=float(emitted[m].sum())
        residual=initial_energy-radiated-remaining-dark
        if abs(residual)>1e-8 or abs(frontier[m].sum()+terminal[m].sum()-1)>1e-11:
            raise ValueError('cascade probability or energy conservation failure')
        summary.append(dict(model=name,unresolved_first_hit_probability=float(frontier[m].sum()),
            terminal_probability=float(terminal[m].sum()),resolved_photons_per_preparation=float(photons[m].sum()),
            resolved_emitted_energy_cm=radiated,unresolved_energy_cm=remaining,
            unresolved_energy_fraction=remaining/initial_energy,known_terminal_energy_cm=dark,
            energy_conservation_error_cm=residual,mean_time_until_terminal_or_unresolved_s=float(mean_wait[m])))
    return dict(photon_yields=photons,emitted_energy_histogram_cm=emitted,frontier=frontier,terminal=terminal,
        visits=visits,summary=summary,line_source=np.array(line_source),line_lower=np.array(line_lower),
        line_gaps_cm=np.array(line_gaps),line_flow=np.concatenate(line_flow,axis=1) if line_flow else np.empty((2,0)))


def profile(gaps,flows,grid,fwhm=10.):
    """Broaden sorted local line groups; Gaussian mass beyond 12 sigma <4e-33."""
    gaps=np.asarray(gaps);flows=np.asarray(flows);grid=np.asarray(grid)
    if grid.ndim!=1 or not len(grid) or np.any(np.diff(grid)<=0) or not np.isfinite(fwhm) or fwhm<=0:
        raise ValueError('An increasing spectral grid and positive finite FWHM are required')
    if gaps.ndim!=1 or flows.shape!=(2,len(gaps)):
        raise ValueError('Two model weights per spectral line are required')
    sigma=fwhm/np.sqrt(8*np.log(2));radius=12*sigma
    keep=(gaps>=grid[0]-radius)&(gaps<=grid[-1]+radius)&np.any(flows!=0,axis=0)
    order=np.argsort(gaps[keep]);gaps=gaps[keep][order];flows=flows[:,keep][:,order]
    out=np.zeros((2,len(grid)))
    for first in range(0,len(gaps),256):
        line=gaps[first:first+256]
        lo=np.searchsorted(grid,line[0]-radius);hi=np.searchsorted(grid,line[-1]+radius,side='right')
        gaussian=np.exp(-.5*((line[:,None]-grid[None,lo:hi])/sigma)**2)/(sigma*np.sqrt(2*np.pi))
        out[:,lo:hi]+=flows[:,first:first+256]@gaussian
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','partition','occupation-diagonal','rates','reference-export','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);start=perf_counter()
    reference=np.load(a.inputs/'reference.npz');partition=VibrationalModePartition(**json.loads(a.partition.read_text())['partition'])
    q=np.load(a.occupation_diagonal);new_columns,energies,mechanics,_,_=model_columns(reference,partition,
        bridge_ratio=0.,harmonic_quadratic=np.diag(q['quadratic_cm']))
    old_columns=reference_columns(reference);prepared=json.loads((a.inputs/'results/q3/preparation.json').read_text())
    carrier=np.asarray(prepared['carrier_modes_one_based'])-1;states=reference['states'];n=states.shape[1]
    lookup={tuple(s):i for i,s in enumerate(states)};rows=[lookup[tuple(np.eye(n,dtype=int)[k])] for k in carrier]
    with np.load(a.inputs/'inputs/dipole.npz') as dipole:weights=np.sum(dipole['D1'][:,carrier]**2,axis=0)
    def preparation(columns):
        x=np.asarray(abs(columns[rows,:]).power(2).T@weights).ravel();return x/x.sum()
    initial=preparation(new_columns);old_initial=preparation(old_columns)
    old_rates,_=load_acquired(a.inputs,reference)
    with np.load(a.rates) as z:
        np.testing.assert_allclose(z['energies_cm'],energies,atol=1e-10,rtol=0)
        new_rates={int(s):(z['lower'][lo:hi].copy(),z['rates_s_inverse'][:,lo:hi].copy())
            for s,lo,hi in zip(z['sources'],z['source_offsets'][:-1],z['source_offsets'][1:])}
    if set(new_rates)!=set(old_rates):raise ValueError('same acquired source inventory required')
    with np.load(a.reference_export) as saved:
        edges=saved['frequency_edges_cm'].copy()
        np.testing.assert_allclose(old_initial,saved['initial_population'],atol=1e-14,rtol=1e-12)
        np.testing.assert_allclose(reference['energies_cm'],saved['energies_cm'],atol=1e-10,rtol=0)
        old=propagate(reference['energies_cm'],old_initial,old_rates,edges)
        for key in ('photon_yields','emitted_energy_histogram_cm','frontier','terminal'):
            np.testing.assert_allclose(old[key],saved[key],atol=1e-11,rtol=1e-11)
    old_seconds=perf_counter()-start;t=perf_counter();new=propagate(energies,initial,new_rates,edges);new_seconds=perf_counter()-t
    grid=np.linspace(2800.,3400.,2401);old_profile=profile(old['line_gaps_cm'],old['line_flow'],grid)
    new_profile=profile(new['line_gaps_cm'],new['line_flow'],grid)
    l1=np.trapezoid(abs(new_profile-old_profile),grid,axis=1)/np.trapezoid(old_profile,grid,axis=1)
    differences={key:float(np.max(abs(new[key]-old[key]))) for key in
        ('photon_yields','emitted_energy_histogram_cm','frontier','terminal','visits')}
    report=dict(states=len(states),acquired_sources=len(new_rates),acquired_downward_pairs=sum(len(x[0]) for x in new_rates.values()),
        mechanics=mechanics,summary=new['summary'],reference_summary=old['summary'],maximum_absolute_differences=differences,
        CH_profile_relative_L1=l1.tolist(),initial_population_total_variation=float(abs(initial-old_initial).sum()/2),
        reference_replay_and_preparation_seconds=old_seconds,new_cascade_propagation_seconds=new_seconds,
        peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024),
        deterministic_propagation=True,cascade_restarted_at_user_request=True,new_electronic_jobs=0,new_property_acquisitions=0,
        scope='Rerun of the accepted resolved-prefix cascade; unacquired sources remain the same explicit absorbing boundaries',
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (a.inputs/'reference.npz',a.partition,a.occupation_diagonal,a.rates,a.reference_export,Path(__file__))})
    if max(l1)>1e-8:raise ValueError('verified complete-bridge cascade does not reproduce its reference profile')
    np.savez_compressed(a.output/'cascade.npz',frequency_edges_cm=edges,energies_cm=energies,initial_population=initial,
        photon_yields=new['photon_yields'],emitted_energy_histogram_cm=new['emitted_energy_histogram_cm'],
        frontier=new['frontier'],terminal=new['terminal'],visits=new['visits'],grid_cm=grid,
        CH_profile=new_profile,reference_CH_profile=old_profile,
        line_source=new['line_source'],line_lower=new['line_lower'],line_gaps_cm=new['line_gaps_cm'],line_flow=new['line_flow'])
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(7,5),sharex=True)
    for m,ax in enumerate(axes):
        ax.plot(grid,old_profile[m],color='black',lw=1.4,label='Saved full reference')
        ax.plot(grid,new_profile[m],color='#b85222',ls='--',lw=1.1,label='Grouped + sparse resonances')
        ax.set_ylabel(f"{'M+E' if m==0 else 'M'} photons / cm$^{{-1}}$")
    axes[0].legend(frameon=False);axes[1].set_xlabel('Wavenumber / cm$^{-1}$');fig.tight_layout()
    fig.savefig(a.output/'CH_cascade_profile.png',dpi=200);fig.savefig(a.output/'CH_cascade_profile.pdf');plt.close(fig)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
