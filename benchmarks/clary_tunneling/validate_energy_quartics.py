"""Independent energy-only Q_aabb validation against Hessian-scan H2CO fields."""
import json,time
from itertools import combinations
import numpy as np
from validate_tiered_irc import (REPORT,MASSES,FormaldehydeSurface,modes,
    saddle_definition,FieldProvider,arrays,metric_jet,observables,serial)
from matrix_gf.tiered_anharmonic import acquire_energy_semidiagonal_quartics


def run():
    started=time.perf_counter();pes=FormaldehydeSurface()
    source=json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    xyz=np.array(source['saddle']['xyz_A']);freq,vectors=modes(pes,xyz,MASSES)
    definition=saddle_definition(xyz)
    fields=np.load(REPORT/'tiered_irc_fields.npz')
    path_report=json.loads((REPORT/'tiered_irc_validation.json').read_text())
    output=dict(schema='matrix.energy_semidiagonal.validation.v1',machine='local laptop',charts={},
                scope='TS finite six-state flux; potential Q_aabb, not a complete quartic tensor or physical rate',
                costs='10 stable pairs: 40 corner energies plus 11 shared origin/axis energies at one step; axes can reuse gradient jobs if steps match')
    for kind in ['cartesian','internal']:
        provider=FieldProvider(pes,xyz,freq,vectors,kind,definition);z=np.zeros(6)
        C=fields[f'{kind}_0_reference_C'];Q=fields[f'{kind}_0_reference_Q']
        pairs=list(combinations(range(1,6),2));raw={};steps=[.06,.09,.12,.18]
        for step in steps:
            raw[step]=acquire_energy_semidiagonal_quartics(provider.energy,z,pairs,steps=step)
        reference=np.array([Q[a,a,b,b] for a,b in pairs]);results=[]
        metric=metric_jet(provider.geometry,MASSES,6);full=provider.acquire(z,.04,primary=range(1,6))
        grad=provider.acquire(z,.04,intermediate=range(1,6));cg,qg=arrays(grad)
        base=observables(provider,full,C,Q,metric)
        for ha,hb in [(.06,.09),(.09,.12),(.12,.18)]:
            qa,qb=raw[ha]['quartic'],raw[hb]['quartic'];mask=raw[ha]['quartic_observed']
            extrap=(hb*hb*qa-ha*ha*qb)/(hb*hb-ha*ha)
            values=np.array([extrap[a,a,b,b] for a,b in pairs]);delta=values-reference
            assisted=Q.copy();assisted[mask]=extrap[mask]
            # Explicit closure for unacquired families; never represented as a measured tensor.
            closed=qg.copy();closed[mask]=extrap[mask]
            obs=observables(provider,full,C,assisted,metric)
            gradobs=observables(provider,full,cg,closed,metric)
            results.append(dict(steps=[ha,hb],maximum_error_cm=float(max(abs(delta))),l2_error_cm=float(np.linalg.norm(delta)),
                reference_assisted_flux_relative_error=np.expm1(np.array(obs['log_finite_canonical_flux'])-base['log_finite_canonical_flux']),
                gradient_energy_closed_model_flux_relative_error=np.expm1(np.array(gradobs['log_finite_canonical_flux'])-base['log_finite_canonical_flux']),
                ground_diagonal_change_cm=np.array(obs['ground_diagonal_at_actions_cm'])-base['ground_diagonal_at_actions_cm'],
                pair_values_cm=values))
        selected=path_report['charts'][kind]['expanded_plan']
        missing_pairs=[p for p in pairs if not set(p)&set(selected['primary_modes'])]
        path_controls=[]
        for number,row in enumerate(path_report['charts'][kind]['points']):
            if row['arc_A_sqrt_amu']!=.385:continue
            center=np.array(row['coordinates']);qa,qb=[acquire_energy_semidiagonal_quartics(provider.energy,center,missing_pairs,steps=h) for h in [.12,.18]]
            mask=qa['quartic_observed'];extrap=(.18**2*qa['quartic']-.12**2*qb['quartic'])/(.18**2-.12**2)
            qref=fields[f'{kind}_{number}_reference_Q']
            path_controls.append(dict(branch=row['branch'],arc=row['arc_A_sqrt_amu'],pairs=missing_pairs,
                maximum_pair_error_cm=float(max(abs(extrap[mask]-qref[mask]),default=0.)),
                energy_evaluations_each_step=[qa['energy_evaluations'],qb['energy_evaluations']]))
        output['charts'][kind]=dict(path_pair_controls=path_controls,pairs=pairs,reference_cm=reference,comparisons=results,
            energies_per_step={str(h):r['energy_evaluations'] for h,r in raw.items()},
            closed_model='3 reactive Hessians + 10 gradients + energy Q_aabb; other unacquired cubic/quartic families explicitly zero, kinetic terms retained')
    output['elapsed_s']=time.perf_counter()-started
    (REPORT/'energy_semidiagonal_validation.json').write_text(json.dumps(serial(output),indent=2)+'\n')
    return output

if __name__=='__main__':run()
