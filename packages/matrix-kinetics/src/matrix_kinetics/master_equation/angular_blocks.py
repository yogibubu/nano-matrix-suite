"""Exact independent-J reduction of a single-well capture master equation.

No J states are averaged or discarded. With no angular transfer, the operator
is a direct sum; each existing solver receives one physical J block. Fluxes
are recombined with their absolute association weights, never equal weights.
"""
import numpy as np


def run_independent_angular_capture(request):
    from .workflow import run_request
    if (len(request.get('wells',()))!=1 or request.get('isomerizations')
            or request.get('schema')!='matrix.kinetics.master_equation.request.v1'):
        raise ValueError('independent angular capture requires a single-well capture request')
    if request.get("radiation"):
        raise ValueError("radiation can couple J blocks; use the full E,J solver")
    well=request['wells'][0]
    j=np.asarray(well.get('J',()),float)
    if j.shape!=np.asarray(well['energy_cm']).shape or not len(j):
        raise ValueError('explicit physical J per well grain required')
    for parameters in request.get('well_bath_parameters',{}).values():
        if any(p.get('angular_frequency_fraction',0)!=0
               or p.get('energy_model')=='tabulated_joint_ej' for p in parameters.values()):
            raise ValueError('angular transfer couples J blocks; use the full E,J solver')
    capture=request['capture'];out=[]
    arraykeys=('energy_cm','width_cm','log_counts','J')
    for label in np.unique(j):
        active=j==label
        if not np.any(np.asarray(capture['crp'])[active]>0):continue
        block={**well,**{k:np.asarray(well[k])[active].tolist()for k in arraykeys}}
        sub=dict(request,wells=[block],capture={**capture,'crp':np.asarray(capture['crp'])[active].tolist()},
            product_channels=[{**ch,'crp':np.asarray(ch['crp'])[active].tolist()}for ch in request['product_channels']])
        sub['execution']={**request.get('execution',{}),'workers':1,'independent_angular_blocks':False}
        result=run_request(sub);out.append(result)
    if not out:raise ValueError('no open angular capture block')
    combined=[]
    for index,row in enumerate(out[0]['rows']):
        rows=[r['rows'][index]for r in out]
        if any((r['temperature_K'],r['pressure_Pa'])!=(row['temperature_K'],row['pressure_Pa'])for r in rows):
            raise ValueError('inconsistent resolved condition ordering')
        capture_rate=sum(r['capture_rate_cm3_molecule_s']for r in rows)
        rates={name:sum(r['rates_cm3_molecule_s'][name]for r in rows)for name in row['rates_cm3_molecule_s']}
        combined.append(dict(temperature_K=row['temperature_K'],pressure_Pa=row['pressure_Pa'],
            capture_rate_cm3_molecule_s=capture_rate,rates_cm3_molecule_s=rates,
            branching={k:v/capture_rate for k,v in rates.items()},
            mean_residence_time_s=sum(r['mean_residence_time_s']*r['capture_rate_cm3_molecule_s']for r in rows)/capture_rate,
            source_reachable_states=sum(r['source_reachable_states']for r in rows),
            population_representation='exact independent-J direct sum',
            stationary_relative_residual=max(r['stationary_relative_residual']for r in rows),
            flux_closure=abs(sum(rates.values())/capture_rate-1),
            diagnostics=dict(independent_angular_blocks=len(rows),matrix_free=True)))
    return {**out[0],'rows':combined,'execution':{**out[0]['execution'],'independent_angular_blocks':len(out)}}
