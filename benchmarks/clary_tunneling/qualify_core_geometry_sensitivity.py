"""Frozen molecular sensitivity to IRC allocation and the shared depth window.

The acquired source potential, occupations, incident thresholds and statistical
measure never change. Energy-clipped branch lengths test geometry extraction;
they do not truncate the source used for transmission.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from matrix_kinetics.advanced_tunneling import SCTPath, kinetic_scale_cm
from matrix_kinetics.quartic_path_core import constant_mass_coordinate
from matrix_kinetics.reaction_path_core import ReactionAsymmetricCore, PathLengthShearedCore
from matrix_kinetics.switched_continuation import SwitchedPathContinuation
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_trinity.statistical_partition import matched_occupation_partition
from qualify_frozen_reaction_cores import frozen_channel_thermal

_W = None


def initialize(snapshot, output, settings, nodes):
    global _W
    p = np.load(snapshot)
    keep = p['keep']; ids = np.flatnonzero(keep)
    path = SCTPath(p['arc'], p['values'][:, 0], p['mass'], p['turn'], p['curvature'],
                   'native_regularized_HDC_path', 'HCH4:SMITH:C3v', 'curvilinear_surface', True)
    q, qw = np.polynomial.legendre.leggauss(nodes)
    _W = dict(path=path, x=constant_mass_coordinate(path), values=p['values'],
              abc=np.stack([p[k][keep] for k in ['A_cm', 'B_cm', 'C_cm']], axis=1),
              ids=ids, output=Path(output), settings=settings, q=(q+1)/2, qw=qw/2,
              beta=1.438776877/np.array([150.,200.,250.,300.,400.,500.,600.,800.,1000.]),
              scale=np.sqrt(2/kinetic_scale_cm()))


def channel(j):
    w = _W; target = w['output']/'channels'/f'{j:05d}.npz'
    if target.exists():return
    path = replace(w['path'], adiabatic_potential_cm=w['values'][:, j])
    base = ReactionAsymmetricCore(*map(float,w['abc'][j]),reaction_energy_cm=-121.32895246433691)
    result=[]
    for setting in w['settings']:
        inner,outer=setting['depth_window']
        core=PathLengthShearedCore(base,left_length=setting['lengths'][0],right_length=setting['lengths'][1],
                                  inner_drop_fraction=inner,outer_drop_fraction=outer)
        model=SwitchedPathContinuation(path,core,inner_drop_fraction=inner,outer_drop_fraction=outer)
        edges=np.unique(np.r_[w['x'],0.,-np.array(model.windows[0]),model.windows[1]])
        grid=np.unique(np.r_[edges[-1],(edges[:-1,None]+np.diff(edges)[:,None]*np.arange(8)/8).ravel()])
        result.append(frozen_channel_thermal(grid,model.potential(grid),w['q'],w['qw'],w['beta'],
                                            9707.553918584224,9707.553918584224,w['scale']))
    tmp=target.with_suffix('.tmp.npz');np.savez_compressed(tmp,thermal=result);tmp.replace(target)


def run(args):
    host=subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()
    if host!='Mac Studio di Vincenzo':raise RuntimeError('verified compute host required')
    start=time.monotonic();args.output.mkdir(parents=True,exist_ok=True);(args.output/'channels').mkdir(exist_ok=True)
    initialize(args.snapshot,args.output,[],args.nodes);w=_W;x=w['x'];source=PchipInterpolator(x,w['values'][:,0])
    lengths=[-float(x[0]),float(x[-1])]
    settings=[dict(label='selected',depth_window=[.1,.8],lengths=lengths)]
    settings += [dict(label=f'window_{a}_{b}',depth_window=[a,b],lengths=lengths) for a,b in [(.08,.75),(.12,.85)]]
    top=float(source(0.));height=top-9707.553918584224; unavailable=[]
    for fraction in [.5,.7,.8]:
        level=top-fraction*height
        roots=[]
        for side in [-1,1]:
            knots=np.r_[0.,x[x<0][::-1]] if side<0 else np.r_[0.,x[x>0]]
            root=None
            for a,b in zip(knots[:-1],knots[1:]):
                if (source(a)-level)*(source(b)-level)<=0:
                    root=brentq(lambda q:float(source(q))-level,min(a,b),max(a,b));break
            roots.append(root)
        if any(v is None for v in roots):unavailable.append(fraction);continue
        settings.append(dict(label=f'energy_clip_{fraction}',depth_window=[.1,.8],lengths=[-roots[0],roots[1]],
                             ground_barrier_drop_fraction=fraction))
    for row in settings:row['eta']=row['lengths'][1]/sum(row['lengths'])
    identity=dict(snapshot=str(args.snapshot),settings=settings,nodes=args.nodes)
    ident=args.output/'identity.json'
    if ident.exists() and json.loads(ident.read_text())!=identity:raise ValueError('preserved sensitivity identity changed')
    ident.write_text(json.dumps(identity,indent=2)+'\n')
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(args.snapshot,args.output,settings,args.nodes)) as pool:
        for count,_ in enumerate(pool.map(channel,range(len(w['ids'])),chunksize=8)):
            if count%500==0:print('CHANNELS',count+1,'/',len(w['ids']),flush=True)
    p=np.load(args.snapshot);T=1.438776877/w['beta'];model=HDCPolynomialEnergy(float(p['bath_zero']),p['bath_nu'],p['bath_x'])
    matched=matched_occupation_partition(model,inverse_temperatures=w['beta'],max_total_quanta=5)
    effective=np.repeat(p['weights'].mean(axis=0)[:,None],len(T),axis=1)
    lookup={tuple(n):i for i,n in enumerate(p['occupation_states'])}
    for n,gaps in zip(matched['tail_anchor_states'],matched['tail_frequencies_cm']):
        f=gaps[np.isfinite(gaps)]
        effective[lookup[tuple(n)]]*=np.exp(-np.log(-np.expm1(-w['beta'][:,None]*f)).sum(axis=1))
    flux=np.zeros((len(settings),len(T)))
    for j,index in enumerate(w['ids']):flux+=np.load(args.output/'channels'/f'{j:05d}.npz')['thermal']*effective[index]
    result=dict(settings=settings,temperatures_K=T.tolist(),relative_flux_change_percent=(100*(flux/flux[0]-1)).tolist(),
                ground_source_height_cm=height,unavailable_energy_drop_fractions=unavailable,
                occupation_completion='unchanged matched positive cones; common reactant and rotational factors cancel',
                source_potential_unchanged=True,compute_host=host,new_source_evaluations=0,elapsed_s=time.monotonic()-start)
    (args.output/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--nodes',type=int,default=384);run(p.parse_args())
