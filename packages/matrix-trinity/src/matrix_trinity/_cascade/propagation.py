"""Conservative finite-reference propagation and spectra."""
import numpy as np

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
    sigma=fwhm/np.sqrt(8*np.log(2));keep=(gaps>=grid[0]-8*sigma)&(gaps<=grid[-1]+8*sigma)
    gaps=gaps[keep];flows=flows[:,keep];out=np.zeros((2,len(grid)))
    for first in range(0,len(gaps),256):
        gaussian=np.exp(-.5*((gaps[first:first+256,None]-grid[None,:])/sigma)**2)/(sigma*np.sqrt(2*np.pi))
        out+=flows[:,first:first+256]@gaussian
    return out
