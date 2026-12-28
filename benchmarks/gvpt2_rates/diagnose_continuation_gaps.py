"""Compare energy continuations on identical sampled backgrounds.

These are diagonal one-quantum gap diagnostics, not broadened polyad peaks
or experimental observables. Holding backgrounds fixed isolates the energy
continuation from proposal and population differences.
"""
from pathlib import Path
import argparse,hashlib,json,platform
import numpy as np
from continued_operators import read_continuation,energies,envelope


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('profiles','diagonal','field','local','radial','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--minimum-mode-frequency-cm',type=float,default=2800.)
    p.add_argument('--compute-host',required=True);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    with np.load(a.diagonal) as z:L=z['linear_cm'];X=z['quadratic_cm']
    with np.load(a.field) as z:modes=np.flatnonzero(z['frequencies_cm']>a.minimum_mode_frequency_cm)
    local=read_continuation(a.local,L,X);radial=read_continuation(a.radial,L,X)
    unit=np.eye(len(L),dtype=int)[modes];cold=energies(unit,L,X);rows=[]
    report=json.loads((a.profiles/'report.json').read_text())
    for record in report['records']:
        E=record['energy_cm']
        if not E:continue
        with np.load(a.profiles/f'E{E:g}/profiles.npz') as z:n=z['backgrounds']
        weights=np.asarray(record['sampling']['sample_importance_weights']);weights/=weights.sum()
        models={}
        for name,continuation in (('raw',None),('radial',radial),('local',local)):
            base=energies(n,L,X,continuation)
            gaps=np.array([energies(n+u,L,X,continuation)-base for u in unit]).T
            shifts=cold-gaps
            models[name]=dict(mean_diagonal_redshift_cm=float(weights@shifts.mean(1)),
                minimum_gap_cm=float(gaps.min()),maximum_gap_cm=float(gaps.max()))
        changed=np.any(n>local[2],axis=1)
        rows.append(dict(energy_cm=E,models=models,sampled_backgrounds=len(n),
            locally_activated_backgrounds=int(changed.sum()),importance_weighted_activated_fraction=float(weights@changed),
            mean_first_order_envelope=float(weights@envelope(n,n,*local))))
    out=dict(host=platform.node(),mode_indices_zero_based=modes.tolist(),records=rows,
        source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (a.local,a.radial,a.diagonal,a.field,a.profiles/'request.json',Path(__file__))},
        scope='Identical local-model background ensemble for all three energy maps. Diagonal gaps averaged equally over selected modes, with sample importance weights. Not spectral peak positions, intensity weighting, independent microcanonical ensembles or experimental validation.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2),flush=True)


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):main()
