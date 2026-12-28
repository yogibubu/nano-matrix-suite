"""Microcanonical constrained-core flux with frozen SAM/LAM/rotor measures.

Reuse the complete occupation/statistical assembly and native transmission.
Each core is prepared once per SAM state; all followed periodic excitations
share its spatial weights. Orbital-reference shifts enter E-V explicitly.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import time
import numpy as np
from scipy.interpolate import PchipInterpolator
from matrix_kinetics.reaction_path_core import ReactionAsymmetricCore,PathLengthShearedCore
from matrix_kinetics.switched_continuation import SwitchedPathContinuation
from matrix_kinetics.quartic_path_core import constant_mass_coordinate
from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
from matrix_rovib.statistical_convolution import convolve_discrete_measure
from matrix_trinity.statistical_partition import matched_occupation_partition
from matrix_trinity.spectral_tail import spectral_matched_tail_factors
from compute_hch4_comparison import uniform_probabilities,_grid
from freeze_reference_sctst_sct import complete_statistics
from qualify_frozen_reaction_cores import serial

_WORK=None


def initialize(input_path,output,step,subdivisions):
    global _WORK
    p=pickle.loads(Path(input_path).read_bytes());x=constant_mass_coordinate(p['path'])
    E=p['data']['origin']+np.arange(0.,35000.+step/2,step)
    _WORK=dict(p=p,x=x,E=E,output=Path(output),step=step,subdivisions=subdivisions,
               source_grid=_grid(np.r_[x,0.],subdivisions),scale=np.sqrt(2/kinetic_scale_cm()))


def one_state(index):
    w=_WORK;p=w['p'];target=w['output']/'states'/f'{index:05d}.npz'
    if target.exists():return index
    values=p['values'][:,index];prepared=None;grid=w['source_grid']
    if p['core_valid'][index]:
        core=ReactionAsymmetricCore(*[float(p[k][index]) for k in ('A','B','C')],reaction_energy_cm=p['reaction_energy_cm'])
        core=PathLengthShearedCore(core,left_length=-w['x'][0],right_length=w['x'][-1])
        path=replace(p['path'],adiabatic_potential_cm=values,allow_endpoint_maximum=True)
        model=SwitchedPathContinuation(path,core)
        grid=_grid(np.r_[w['x'],0.,-np.array(model.windows[0]),model.windows[1]],w['subdivisions'])
        prepared=model.prepare_potential(grid)
    def probability(source,energies,reference_shift):
        potential=(PchipInterpolator(w['x'],source)(grid) if prepared is None else prepared.evaluate(source))
        curve=uniform_probabilities(grid,potential,energies-reference_shift,w['scale'])
        floor=max(float(source[0]+reference_shift),float(source[-1]+reference_shift),p['data']['origin'])
        curve[energies<=floor]=0.
        return curve
    base=np.array([probability(values,w['E'],shift) for shift in p['energy_shifts_cm']])
    total=np.zeros_like(base)
    if len(p['remaining_LAM_energies']):
        for method in range(len(base)):
            total[method]=convolve_discrete_measure(base[method],w['step'],p['remaining_LAM_energies'],
                              p['remaining_LAM_weights'],algorithm='positive_direct')[:len(w['E'])]
    for pair,energy,weight in zip(p['selected_LAM_pairs'],p['selected_LAM_energies'],p['selected_LAM_weights']):
        source=values+p['LAM_gaps'][:,0,pair[0]]+p['LAM_gaps'][:,1,pair[1]]-energy
        for method,shift in enumerate(p['energy_shifts_cm']):
            total[method]+=weight*probability(source,w['E']-energy,shift)
    temporary=target.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,occupation=p['data']['states'][index],cumulative=total)
    temporary.replace(target)
    return index


def run(args):
    host=subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()
    if host!='Mac Studio di Vincenzo':raise RuntimeError('verified Mac Studio required')
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'states').mkdir(exist_ok=True)
    identity=dict(input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                  driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),step_cm=args.step,subdivisions=args.subdivisions)
    target=args.output/'identity.json'
    if target.exists() and json.loads(target.read_text())!=identity:raise ValueError('preserved flux input identity changed')
    target.write_text(json.dumps(identity,indent=2)+'\n');initialize(args.input,args.output,args.step,args.subdivisions)
    p=_WORK['p'];pending=[j for j in range(len(p['A']))if not(args.output/'states'/f'{j:05d}.npz').exists()]
    start=time.monotonic();print('SAM',len(p['A']),'PENDING',len(pending),'LAM',len(p['selected_LAM_pairs']),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(args.input,args.output,args.step,args.subdivisions))as pool:
        for count,_ in enumerate(pool.map(one_state,pending,chunksize=1)):
            if count%10==0:print('COMPLETE',count+1,'/',len(pending),'seconds',time.monotonic()-start,flush=True)
    table=[]
    for j in range(len(p['A'])):
        a=np.load(args.output/'states'/f'{j:05d}.npz')
        if not np.array_equal(a['occupation'],p['data']['states'][j]):raise ValueError('occupation checkpoint mismatch')
        table.append(a['cumulative'])
    table=np.array(table);d=dict(p['data'],extra_spectral_sectors=[],output_directory=args.output)
    d['logden']=d['logden']+np.log1p(p['reactant_spectral_change'])
    beta=1.438776877/d['T'];tail=None
    if p['spectral_tail_levels'] is not None:
        matched=matched_occupation_partition(d['model'],inverse_temperatures=beta,max_total_quanta=d['maximum'])
        tail=spectral_matched_tail_factors(d['model'],matched,p['spectral_tail_levels'],inverse_temperatures=beta,coupled_pair=(0,1))
    result=complete_statistics(d,_WORK['E'],table,spectral_tail=tail)
    result.update(temperatures_K=d['T'],names=p['labels'],reaction_energy_cm=p['reaction_energy_cm'],
        energy_constraint_source=p['energy_constraint_source'],energy_shifts_cm=p['energy_shifts_cm'],
        compute_host=host,identity=identity,new_source_evaluations=0,elapsed_s=time.monotonic()-start,
        followed_LAM_pairs=len(p['selected_LAM_pairs']),remaining_LAM_pairs=len(p['remaining_LAM_energies']))
    (args.output/'rates.json').write_text(json.dumps(serial(result),indent=2)+'\n')
    np.savez_compressed(args.output/'channel_spectra.npz',cumulative=table,energy_cm=_WORK['E'])
    print('RATES',result['rates'].tolist(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--step',type=float,default=5.)
    p.add_argument('--subdivisions',type=int,default=8);p.add_argument('--workers',type=int,default=6)
    run(p.parse_args())
