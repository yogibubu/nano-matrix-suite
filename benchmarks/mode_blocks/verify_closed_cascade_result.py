"""Independent absorbing-chain solution for one closed corrected cascade."""
import argparse,json,socket
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits
from requalify_cascade import atomic,save,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--observables',type=Path,required=True);p.add_argument('--compute-host',required=True)
    p.add_argument('--molecule',default='Molecular')
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    report=json.loads((a.observables/'report.json').read_text())
    record=next(r for r in report['preparations'] if r['preparation']=='highest_closed_source')
    if not record['coverage_target_reached'] or not record['full_cooling_time_available']:raise ValueError('Closed reference cascade required')
    with np.load(a.observables/'highest_closed_source.npz') as z:
        energies=z['energies_cm'];initial=z['initial_population'];grid=z['grid_cm'];expected=z['profile_photons_per_cm'];identity=str(z['identity'])
    source=int(np.flatnonzero(initial)[0]);columns={}
    for name,digest in report['source_sha256'].items():
        path=Path(name)
        if sha(path)!=digest:raise ValueError('Changed acquired source')
        with np.load(path) as z:columns[int(z['source'])]=(z['lower'],z['rates'])
    results=[];line_maps=[];sig=10/np.sqrt(8*np.log(2));fullgrid=np.linspace(0.,max(8500.,energies[source]+100),8501)
    fullprofiles=[]
    for m in range(2):
        reached={source};todo=[source]
        while todo:
            s=todo.pop()
            if energies[s]<=1e-9:continue
            if s not in columns:raise ValueError('Unknown emitting descendant',s)
            lower,rates=columns[s]
            for dest in lower[rates[m]>0]:
                dest=int(dest)
                if dest not in reached:reached.add(dest);todo.append(dest)
        nodes=np.array(sorted(reached,key=lambda i:energies[i]));index={int(s):j for j,s in enumerate(nodes)}
        if len(nodes)>3000:raise MemoryError('Independent triangular-control workspace guard')
        transition=np.zeros((len(nodes),len(nodes)));gamma=np.zeros(len(nodes))
        for j,s in enumerate(nodes):
            if energies[s]<=1e-9:continue
            lower,rates=columns[int(s)];gamma[j]=rates[m].sum()
            for dest,rate in zip(lower,rates[m]):
                if rate>0:transition[index[int(dest)],j]=rate/gamma[j]
        np.testing.assert_array_equal(np.tril(transition),0.)
        start=np.zeros(len(nodes));start[index[source]]=1
        visits=solve_triangular(np.eye(len(nodes))-transition,start,lower=False)
        emit=gamma>0;photons=float(visits[emit].sum());waiting=float(np.sum(visits[emit]/gamma[emit]));terminal=float(visits[~emit].sum())
        gaps=[];flows=[];pairs=[]
        for j,s in enumerate(nodes):
            for i in np.flatnonzero(transition[:,j]>0):
                gaps.append(energies[s]-energies[nodes[i]]);flows.append(visits[j]*transition[i,j]);pairs.append((int(s),int(nodes[i])))
        gaps=np.array(gaps);flows=np.array(flows);energy=float(gaps@flows)
        # Independent Gaussian evaluation uses line-by-line accumulation,
        # distinct from the chunked profile implementation used by the exporter.
        actual=np.zeros(len(grid));full=np.zeros(len(fullgrid))
        for gap,weight in zip(gaps,flows):
            actual+=weight*np.exp(-.5*((grid-gap)/sig)**2)/(sig*np.sqrt(2*np.pi))
            full+=weight*np.exp(-.5*((fullgrid-gap)/sig)**2)/(sig*np.sqrt(2*np.pi))
        ref=record['summary'][m]
        np.testing.assert_allclose([photons,waiting,energy,terminal],
            [ref['resolved_photons_per_preparation'],ref['mean_time_until_terminal_or_unresolved_s'],ref['resolved_emitted_energy_cm'],ref['terminal_probability']],rtol=1e-11,atol=1e-10)
        np.testing.assert_allclose(actual,expected[m],rtol=1e-10,atol=1e-14)
        np.testing.assert_allclose(energy,energies[source],atol=1e-8,rtol=0)
        results.append(dict(model=ref['model'],reachable_states=len(nodes),nonzero_transitions=len(gaps),
            photons=photons,mean_cooling_time_s=waiting,radiated_energy_cm=energy,terminal_probability=terminal,
            spectral_relative_L1=float(np.sum(abs(actual-expected[m]))/np.sum(abs(expected[m])))))
        save(a.observables/f'closed_graph_{m}.npz',original_indices=nodes,energies_cm=energies[nodes],
            transition_probabilities=transition,total_rates_s_inverse=gamma,initial_population=start,
            visits=visits,line_pairs=np.array(pairs),line_gaps_cm=gaps,line_photon_yields=flows,reference_identity=identity)
        fullprofiles.append(full);line_maps.append(dict(zip(pairs,flows)))
    save(a.observables/'closed_spectra.npz',grid_cm=fullgrid,photon_profiles=np.array(fullprofiles),reference_identity=identity)
    with (a.observables/'closed_lines.csv').open('w') as stream:
        stream.write('source,lower,frequency_cm,photons_M_plus_E,photons_M\n')
        for s,d in sorted(set(line_maps[0])|set(line_maps[1])):
            stream.write(f'{s},{d},{energies[s]-energies[d]:.12g},{line_maps[0].get((s,d),0):.12g},{line_maps[1].get((s,d),0):.12g}\n')
    atomic(a.observables/'independent_verification.json',dict(passed=True,reference_identity=identity,
        source=source,initial_energy_cm=float(energies[source]),models=results,
        method='Independent triangular absorbing-chain solve and line-by-line spectrum; exact-zero reachability only',
        scope='One specified source in the corrected finite saved reference, not an energy-window average or support-convergence claim'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(7,5.5))
    for ax in axes:
        for k,(label,color) in enumerate((('M+E','#9e3d28'),('M','#174b75'))):ax.plot(fullgrid,fullprofiles[k],label=label,color=color,lw=1.2)
        ax.set_ylabel('Photons / cm$^{-1}$');ax.set_ylim(bottom=0)
    axes[0].set_xlim(0,8500);axes[0].legend(frameon=False);axes[0].set_title(f'{a.molecule}: closed cascade from {energies[source]:.2f} cm$^{{-1}}$')
    axes[1].set_xlim(2700,3400);axes[1].set_xlabel('Wavenumber / cm$^{-1}$')
    fig.tight_layout();fig.savefig(a.observables/'closed_cascade.png',dpi=180);fig.savefig(a.observables/'closed_cascade.pdf');plt.close(fig)
    print(json.dumps(results),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
