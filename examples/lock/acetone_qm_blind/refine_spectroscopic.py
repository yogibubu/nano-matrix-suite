"""Numerical requalification and residual Watson refinement of the physical case."""
from __future__ import annotations
import argparse,importlib.util,json,time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_rovib import fit_global_lam_spectra
from matrix_rovib.lam_fit import _lam_variable,_apply_lam_variables
from matrix_rovib.lam_qualification import _evaluate,refine_lam_grid
from matrix_rovib.lam_checkpoint import read_lam_workspace

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];REPORTS=ROOT/'docs/reports'
spec=importlib.util.spec_from_file_location('physical',HERE/'refine_physical.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
SOURCE=REPORTS/'lock_acetone_physical_refinement_20261019.json'


def problem(source_path=SOURCE):
    source=json.loads(source_path.read_text());states=source['request']['datasets'][0]['request']['lam_states'];base,local,_=m.setup(source_path.with_suffix('.checkpoint.json'),states)
    return base,local,source


def precision(output,source_path=SOURCE):
    base,local,source=problem(source_path);variables=tuple(_lam_variable(v,base,k,{}) for k,v in enumerate(local['variables']))
    values=np.array([v['initial'] for v in local['variables']]);physical=_apply_lam_variables(base,variables,values)
    path=source_path.with_suffix('.workspace.npz')
    with np.load(path,allow_pickle=False) as a:contract=json.loads(str(a['metadata'].item()))['contract']
    native=read_lam_workspace(path,contract=contract)['native']['acetone'];before=native['reference'];old_surface=physical
    old_context=dict(observations=native['observations'],mapping={j:{i:i for i in range(len(b.levels))} for j,b in before.blocks.items()})
    raw=deepcopy(local);raw['variables']=[];raw['options']['lam_contraction']='moving'
    for row,resolved in zip(raw['observations'],native['observations'],strict=True):
        for side in ('lower','upper'):row[side]=dict(J=resolved[side].J,reference_index=resolved[side].reference_index)
    old_frequency=np.array([before.blocks[r['upper'].J].energies_MHz[r['upper'].reference_index]-before.blocks[r['lower'].J].energies_MHz[r['lower'].reference_index] for r in native['observations']])
    records=[];started=time.perf_counter()
    for grid,count,cut in ((54,600,24),(54,750,24),(54,900,24),(66,900,24),(66,900,27)):
        surface=refine_lam_grid(physical,(grid,grid));candidate=deepcopy(raw);candidate['lam_states']=count;candidate['options']['fourier_cutoffs']=[cut,cut]
        state=_evaluate(surface,candidate,reference=(before,old_surface,old_context))
        difference=state['frequency']-old_frequency
        records.append(dict(grid=grid,requested_lam=count,actual_lam=len(state['solved'].basis.energies_MHz),cutoff=cut,
            maximum_change_MHz=float(np.max(abs(difference))),changes_MHz=difference.tolist(),seconds=time.perf_counter()-started))
        print({k:v for k,v in records[-1].items() if k!='changes_MHz'},flush=True)
        before=state['solved'];old_surface=surface;old_context=state['context'];old_frequency=state['frequency']
        for row,resolved in zip(raw['observations'],state['context']['observations'],strict=True):
            for side in ('lower','upper'):row[side]=dict(J=resolved[side].J,reference_index=resolved[side].reference_index)
        m.mod.mod.write(output,dict(schema='matrix.lock.acetone_postfit_precision.v1',records=records,
            source=source_path.name,scope='fixed fitted parameters; first comparison rebuilds the frozen Galerkin span'))


def quartic(output,coupled=False):
    base,local,source=problem();seed,data=m.mod.mod.module()._inputs(HERE)
    # These coefficients are residual small-amplitude distortion after the
    # explicit LAM contribution, not total ground-state QM quartic constants.
    local['lam_states']=600
    base=replace(base,quartic_distortion_MHz=np.ones(base.grid_shape+(5,)),distortion_reduction='A')
    for i,row in enumerate(local['observations']):row['uncertainty_MHz']=data['lines'][i]['experimental_uncertainty_MHz']
    for k in range(5):local['variables'].append(dict(name=f'residual_quartic_{k}_MHz',path=f'quartic.{k}.scale',initial=0.,scale=.005,lower=-1.,upper=1.))
    source_checkpoint=output.with_suffix('.checkpoint.json')
    if not source_checkpoint.exists() and coupled:
        source_checkpoint=REPORTS/'lock_acetone_spectroscopic_quartic_20261019.checkpoint.json'
    previous=[]
    if source_checkpoint.exists():
        previous=json.loads(source_checkpoint.read_text())['optimizer_state']['values']
        for variable,value in zip(local['variables'],previous):variable['initial']=value
    if coupled:
        local['variables'].extend([
            dict(name='V33_sine_correction_MHz',path='potential.fourier.sin,sin.3,3',initial=0.,scale=100000.,lower=-900000.,upper=900000.,prior=dict(value=0.,sigma=.15*87.997*29979.2458)),
            dict(name='kinetic_cross_scale',path='F.0.1.scale',initial=1.,scale=.1,lower=.5,upper=1.5,prior=dict(value=1.,sigma=.2)),
            dict(name='rho_transverse_first',path='rho.1.0.scale',initial=1.,scale=.05,lower=.5,upper=1.5,prior=dict(value=1.,sigma=.15)),
            dict(name='rho_transverse_second',path='rho.1.1.scale',initial=1.,scale=.05,lower=.5,upper=1.5),
        ])
    if coupled and len(previous)==15:
        for k in range(3):local['variables'][12+k]['initial']=previous[12+k]
        local['variables'][15]['initial']=previous[14]
    # Rebind the declared source labels in the rebuilt span at this accepted
    # parameter point. Numeric eigenvalue indices are not portable between spans.
    normalized=tuple(_lam_variable(v,base,k,{}) for k,v in enumerate(local['variables']))
    physical=_apply_lam_variables(base,normalized,np.array([v['initial'] for v in local['variables']]))
    reference=m.solve_lam_rotation(physical,j_values=range(7),lam_state_count=600,level_count=256,
        diagonalizer_backend='scipy',fourier_cutoffs=[24,24])
    for observation,row in zip(local['observations'],data['lines'],strict=True):
        for side in ('lower','upper'):
            state=row[side]
            level=m.resolve_lam_erham_level(reference,J=state['J'],label=state['rank'],
                translation_labels=tuple(map(int,row['symmetry'])),orders=base.symmetry_orders,torsional_state=1)
            observation[side]=dict(J=state['J'],reference_index=level.index)
    request=m.mod.mod.global_request(local,[v['name'] for v in local['variables']])
    if coupled:
        request['variables']=[v for v in request['variables'] if v['name'] not in ('rho_transverse_first','rho_transverse_second')]
        request['variables'].append(dict(name='rho_transverse_scale',initial=local['variables'][14]['initial'],scale=.05,
            targets=[dict(system='acetone',path=f'rho.1.{i}.scale') for i in range(2)]))
    request['options'].update(max_nfev=120,initial_trust_radius=.1,checkpoint_path=str(output.with_suffix('.checkpoint.json')),
        workspace_checkpoint_path=str(output.with_suffix('.workspace.npz')))
    started=time.perf_counter();result=fit_global_lam_spectra({'acetone':base},request)
    m.mod.mod.write(output,dict(schema='matrix.lock.acetone_spectroscopic_fit.v1',result=result,request=request,
        metrics=m.mod.mod.metrics(result['comparisons']),seconds=time.perf_counter()-started,
        scope='laboratory uncertainties; QM predicates on physical fields; five general residual A-reduction quartic operators; optional independent PES sine coupling, kinetic cross coupling and symmetry-tied rho orientation; no total-quartic double counting or holdout fitting'))
    print(dict(success=result['success'],metrics=m.mod.mod.metrics(result['comparisons']),seconds=time.perf_counter()-started),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['precision','quartic']);p.add_argument('--out',required=True,type=Path);p.add_argument('--coupled',action='store_true');p.add_argument('--source',type=Path,default=SOURCE);a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.phase=='quartic':quartic(a.out,a.coupled)
        else:precision(a.out,a.source)
if __name__=='__main__':main()
