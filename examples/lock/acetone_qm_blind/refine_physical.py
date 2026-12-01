"""Physical excited-state refinement with the published coupled QM PES."""
from __future__ import annotations
import argparse,importlib.util,json,time
from dataclasses import replace
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_rovib import solve_lam_rotation,fit_global_lam_spectra
from matrix_rovib.lam_fit import _multi_lam_fourier_field,_lam_variable,_apply_lam_variables
from matrix_rovib.lam_external_labels import resolve_lam_erham_level

ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('recovery',HERE.parent/'close_physical_methods.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
CM=29979.2458


def setup(checkpoint=None,states=450):
    seed,data=mod.mod.module()._inputs(HERE);details=json.loads((HERE/'qm_effective_surface.json').read_text())
    base=mod.mod.module()._surface(seed,54)
    potential=sum(t['value']*CM*_multi_lam_fourier_field(base,','.join(t['functions']),','.join(map(str,t['harmonics']))) for t in details['potential_terms'])
    rho=base.rho.copy();rho[...,1]*=-1
    base=replace(base,potential_MHz=potential,F_MHz=np.broadcast_to(np.array(details['kinetic_mean'])*CM,base.grid_shape+(2,2)).copy(),rho=rho)
    request=json.loads((HERE/'physical_fit_request.json').read_text())
    if checkpoint is not None and checkpoint.exists():
        saved=json.loads(checkpoint.read_text())['optimizer_state']
        for variable,value in zip(request['variables'],saved['values'],strict=True):variable['initial']=value

    request['lam_states']=states;request['levels_per_j']=256
    request['options'].update(fourier_cutoffs=[24,24],lam_contraction='fixed',basis_response_states=0)
    normalized=tuple(_lam_variable(v,base,k,{}) for k,v in enumerate(request['variables']))
    physical=_apply_lam_variables(base,normalized,np.array([v['initial'] for v in request['variables']]))
    reference=solve_lam_rotation(physical,j_values=range(7),lam_state_count=states,level_count=256,
        diagonalizer_backend='scipy',fourier_cutoffs=[24,24])
    observations=[]
    for i,row in enumerate(data['lines']):
        selectors={}
        for side in ('lower','upper'):
            state=row[side]
            level=resolve_lam_erham_level(reference,J=state['J'],label=state['rank'],
                translation_labels=tuple(map(int,row['symmetry'])),orders=base.symmetry_orders,torsional_state=details['torsional_state'])
            selectors[side]=dict(J=state['J'],reference_index=level.index)
        observations.append(dict(label=f"source-{row['source_line']}",frequency_MHz=row['frequency_MHz'],
            uncertainty_MHz=100.,role='validation' if i%5==2 else 'training',**selectors))
    request['observations']=observations
    return base,request,dict(method='ERHAM physical sigmas, declared first excited band, canonical Ka families and within-family Kc energy ordering at the saved parameter point; no empirical reassignment')


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--states',type=int,default=600);p.add_argument('--workers',type=int,default=1);a=p.parse_args(argv)
    with threadpool_limits(limits=1):
        started=time.perf_counter();base,local,tracking=setup(a.out.with_suffix('.checkpoint.json'),a.states);names=[v['name'] for v in local['variables']]
        global_request=mod.mod.global_request(local,names)
        global_request['options'].update(workers=a.workers,max_nfev=100,initial_trust_radius=.1,checkpoint_path=str(a.out.with_suffix('.checkpoint.json')),
            workspace_checkpoint_path=str(a.out.with_suffix('.workspace.npz')))
        result=fit_global_lam_spectra({'acetone':base},global_request)
        report=dict(schema='matrix.lock.acetone_physical_refinement.v1',result=result,request=global_request,
            metrics=mod.mod.metrics(result['comparisons']),source_to_restart_tracking=tracking,seconds=time.perf_counter()-started,
            scope='published effective potential, kinetic mean, physical translation sectors and first excited torsional band; original 35/9 split retained; 100 MHz declared model error')
        mod.mod.write(a.out,report);print(dict(success=result['success'],metrics=report['metrics'],seconds=report['seconds']),flush=True)
if __name__=='__main__':main()
