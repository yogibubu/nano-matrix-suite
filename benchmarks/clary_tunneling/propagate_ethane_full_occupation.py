"""Frozen-WL trace with complete coupled SAM occupations and local channels.

Every sampled occupation uses the full acquired field, including all mixed X.
The original internal path, followed torsional DVR and quantum rotor are reused.
Invalid local reaction slopes use the resident SCT path, never a sign repair.
No source PES acquisition and no multidimensional propagation.
"""
from pathlib import Path
import argparse,hashlib,json,pickle,subprocess,sys,time
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.interpolate import PchipInterpolator
from scipy.special import logsumexp
from scipy.special import roots_legendre
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p)for p in (ROOT/'packages').glob('*/src')]
from matrix_sentinel.occupation_regularization import radial_tangent_energies
from matrix_kinetics.quartic_path_core import constant_mass_coordinate
from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
from matrix_kinetics.switched_continuation import SwitchedPathContinuation
from matrix_kinetics.rates import C_CM_S,HC_OVER_KB_CM_K
from compute_hch4_comparison import uniform_probabilities,_grid
OUT=ROOT/'docs/reports/ethane_full_occupation_20261102'
_W=None


def polynomial_from_anchors(states,values):
    """Recover exactly the complete quadratic field from its 0/1/2 anchors."""
    lookup={tuple(n):float(v)for n,v in zip(states,values)};m=states.shape[1]
    z=np.zeros(m,int);e0=lookup[tuple(z)];nu=np.zeros(m);x=np.zeros((m,m))
    for i in range(m):
        n=z.copy();n[i]=1;nu[i]=lookup[tuple(n)]-e0
        n[i]=2;x[i,i]=(lookup[tuple(n)]-e0-2*nu[i])/2
        for j in range(i):
            n=z.copy();n[i]=n[j]=1
            x[i,j]=x[j,i]=lookup[tuple(n)]-e0-nu[i]-nu[j]
    return e0,nu,x


def polynomial(n,coeff):
    e0,nu,x=coeff
    return e0+n@nu+(n*(n-1))@np.diag(x)+.5*np.einsum('bi,ij,bj->b',n,x-np.diag(np.diag(x)),n)


def initialize_worker(order,subdivisions,eta,path_model):
    global _W
    d=pickle.loads((ROOT/'ethane_kinetic_source/prepared_inputs.pickle').read_bytes())['inputs'][0]
    base=ROOT/'docs/reports/ethane_adiabatic_lam_sam_20261027/selected_SAM'
    levels=np.load(base/'path_levels_b121_g4096.npz')['levels_cm']
    changes=json.loads((base/'model_b121_g4096.json').read_text());delta=changes['TS_LAM_ground_change_cm']
    rows=[dict(np.load(p))for p in (ROOT/'docs/reports/ethane_local_torsion_rates_20261026/path_fields').glob('node_*.npz')]
    rows.sort(key=lambda r:float(r['arc']));center=next(i for i,r in enumerate(rows)if float(r['arc'])==0.)
    if len(rows)!=len(d['values']):raise ValueError('Incomplete acquired path')
    for side in [-1,1]:
        last=rows[center]['vectors']
        for r in sorted([r for r in rows if side*float(r['arc'])>0],key=lambda r:abs(float(r['arc']))):
            p=linear_sum_assignment(-abs(last.T@r['vectors']))[1]
            r['fundamentals_cm']=r['fundamentals_cm'][p];r['x_matrix_cm']=r['x_matrix_cm'][np.ix_(p,p)]
            r['vectors']=r['vectors'][:,p];last=r['vectors']
    x=constant_mass_coordinate(d['path']);grid=_grid(np.r_[x,0.],subdivisions)
    gl,gw=roots_legendre(order)
    _W=dict(d=d,levels=levels,delta=delta,rows=rows,eta=eta,grid=grid,x=x,gl=gl,gw=gw,
        scale=np.sqrt(2/kinetic_scale_cm()),beta=HC_OVER_KB_CM_K/d['T'],
        B=polynomial_from_anchors(d['states'],d['B']),C=polynomial_from_anchors(d['states'],d['C']),
        path_model=path_model,subdivisions=subdivisions)


def one_state(item):
    index,state,cache_root=item;w=_W;d=w['d'];n=np.asarray(state,np.int64)[None,:]
    path=Path(cache_root)/f'{index:07d}.npz'
    if path.exists():return index
    e=radial_tangent_energies(n,d['model'].fundamentals_cm,d['model'].x_matrix_cm,eta=w['eta'])[0]
    A=d['model'].zero_point_cm+e+w['delta'];B=float(polynomial(n,w['B'])[0]);C=float(polynomial(n,w['C'])[0])
    if w['path_model']=='full':
        values=np.array([radial_tangent_energies(n,r['fundamentals_cm'],r['x_matrix_cm'],eta=w['eta'])[0] for r in w['rows']])+d['values'][:,0]+w['delta']
    else:
        remaining=d['maximum'];anchor=np.zeros(n.shape[1],int)
        for i in range(len(anchor)):
            anchor[i]=min(int(n[0,i]),remaining);remaining-=anchor[i]
        lookup={tuple(s):i for i,s in enumerate(d['states'])};j=lookup[tuple(anchor)]
        values=d['values'][:,j]+e-(d['model'].energies(anchor[None,:])[0]-d['model'].zero_point_cm)+w['delta']
    beta=w['beta'];levels=w['levels'];saddle=int(np.argmin(abs(w['x'])));lam0=levels[saddle,0]
    all_values=values[:,None]+levels-lam0
    floors=np.maximum(np.maximum(all_values[0],all_values[-1]),d['R0'])
    upper=np.exp(-beta[None,:]*(floors[:,None]-d['origin']))/beta
    remaining_upper=np.cumsum(upper[::-1],axis=0)[::-1]
    total=np.zeros((2,len(beta)));count=0;fallback=not (B>0 and C>0)
    raw=d['model'].energies(n)[0]-d['model'].zero_point_cm
    fallback=fallback or abs(e-raw)>1e-7
    for j in range(len(levels[0])):
        v=all_values[:,j];floor=floors[j]
        current=replace(d['path'],adiabatic_potential_cm=v,allow_endpoint_maximum=True)
        source=PchipInterpolator(w['x'],v);grid=w['grid'];vs=source(grid)
        if fallback:vg=vs;hybrid_grid=grid
        else:
            core=ActionEquivalentEckartCore(A+float(levels[saddle,j]-lam0),B,C)
            joined=SwitchedPathContinuation(current,core)
            hybrid_grid=_grid(np.r_[w['x'],0.,-np.array(joined.windows[0]),joined.windows[1]],w['subdivisions'])
            vg=joined.potential(hybrid_grid)
        for method,(q,pot) in enumerate(((grid,vs),(hybrid_grid,vg))):
            # Open Gaussian nodes handle the physical threshold discontinuity.
            # Above the reflected barrier the resident kernel is exactly one;
            # its canonical integral is analytic, with no energy extrapolation.
            top=max(float(max(pot)),floor);end=max(floor,2*top-floor)
            E=(end+floor)/2+w['gl']*(end-floor)/2
            prob=uniform_probabilities(q,pot,E,w['scale'])
            total[method]+=(w['gw'][:,None]*prob[:,None]*np.exp(-beta[None,:]*(E[:,None]-d['origin']))).sum(axis=0)*(end-floor)/2+np.exp(-beta*(end-d['origin']))/beta
        count=j+1
        rest=np.zeros(len(beta)) if count==len(levels[0]) else remaining_upper[count]
        if np.all(rest<.0005*np.min(total,axis=0)):break
    temporary=path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,state=n[0],thermal=total/3.,LAM_channels=count,
        omitted_LAM_upper=rest/3.,SCT_fallback=fallback,reactive_B=B,reactive_C=C)
    temporary.replace(path)
    return index


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Verified Mac Studio required')
    parser=argparse.ArgumentParser();parser.add_argument('--order',type=int,default=256);parser.add_argument('--subdivisions',type=int,default=4);parser.add_argument('--workers',type=int,default=4);parser.add_argument('--eta',type=float,default=.25);parser.add_argument('--path-model',choices=['full','shifted_anchor'],default='full');parser.add_argument('--limit',type=int,default=0);args=parser.parse_args()
    measure=OUT/'eta_0p25';archive=pickle.loads((measure/'occupation_measure.pickle').read_bytes())
    rows=np.array(list(archive),np.int64);counts=np.array(list(archive.values()));states,inverse=np.unique(rows[:,1:],axis=0,return_inverse=True)
    initialize_worker(args.order,args.subdivisions,args.eta,args.path_model);w=_W;d=w['d']
    energies=radial_tangent_energies(states,d['model'].fundamentals_cm,d['model'].x_matrix_cm)
    edges=np.linspace(0,45000.,321);bins=np.minimum(319,np.searchsorted(edges,energies,side='right')-1)
    diag=json.loads((measure/'diagnostics.json').read_text());dos=np.array(diag['density_of_states_by_ladder'])
    visits=np.zeros((4,320));np.add.at(visits,(rows[:,0],bins[inverse]),counts)
    weights=np.zeros((len(states),4));np.add.at(weights,(inverse,rows[:,0]),counts*dos[rows[:,0],bins[inverse]]/visits[rows[:,0],bins[inverse]])
    order=np.argsort(energies,kind='stable')
    label=f'{args.path_model}_eta{args.eta:g}_q{args.order}_s{args.subdivisions}'
    out=OUT/label;out.mkdir(exist_ok=True);cache=out/'states';cache.mkdir(exist_ok=True)
    fingerprint=hashlib.sha256(states.tobytes()+Path(__file__).read_bytes()).hexdigest()
    identity=out/'identity.json'
    if identity.exists() and json.loads(identity.read_text())['fingerprint']!=fingerprint:raise ValueError('Occupation or code identity changed; preserve completed channel cache')
    identity.write_text(json.dumps(dict(fingerprint=fingerprint,states=len(states),path_model=args.path_model,new_PES_points=0),indent=2)+'\n')
    np.savez_compressed(out/'occupation_measure.npz',states=states,energies_cm=energies,weights_by_ladder=weights)
    chosen=order[:args.limit] if args.limit else order
    jobs=[(int(i),states[i],str(cache))for i in chosen if not(cache/f'{i:07d}.npz').exists()]
    start=time.perf_counter();print('STATES',len(states),'PENDING',len(jobs),'EXISTING',len(chosen)-len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize_worker,initargs=(args.order,args.subdivisions,args.eta,args.path_model))as pool:
        for k,i in enumerate(pool.map(one_state,jobs,chunksize=8)):
            if k%64==0:print('COMPLETE',k+1,'/',len(jobs),'state',i,'seconds',time.perf_counter()-start,flush=True)
    completed=np.array([i for i in order if(cache/f'{i:07d}.npz').exists()],int)
    thermal=np.array([np.load(cache/f'{i:07d}.npz')['thermal'] for i in completed])
    flux=np.einsum('sl,smt->lmt',weights[completed],thermal)
    base=ROOT/'docs/reports/ethane_adiabatic_lam_sam_20261027/selected_SAM'
    rnew=np.load(base/'path_levels_b121_g4096.npz')['reactant_levels_cm'];rold=np.load(ROOT/'docs/reports/ethane_local_torsion_rates_20261026/reactant_torsion.npz')['levels_cm']
    delta_logq=logsumexp(-w['beta'][:,None]*rnew,axis=1)-logsumexp(-w['beta'][:,None]*rold,axis=1)
    rot=logsumexp(np.log(d['rotation_weights'])[None,:]-w['beta'][:,None]*d['rotation_energy'],axis=1)
    factor=C_CM_S*np.exp(d['logvolume']+rot-d['logden']-delta_logq-w['beta']*d['origin'])
    rates=flux*factor
    report=dict(temperatures_K=d['T'].tolist(),methods=['SCT','SCTST+SCT'],rates=rates.mean(axis=0).tolist(),replica_rates=rates.tolist(),
        relative_standard_error=(rates.std(axis=0,ddof=1)/2/rates.mean(axis=0)).tolist(),
        completed_occupations=len(completed),sampled_occupations=len(states),all_sampled_states_completed=len(completed)==len(states),
        core_nonpositive_slope_policy='SCT path; no sign repair or omitted statistical weight',
        occupation_model='all 19 SAM, 171 mixed X; common coercive energy; no matched-gap reservoirs',
        source_PES_calls=0,LAM='followed periodic variable-inertia DVR, symmetry divisor three once',rotation='same quantum B0 spectral convolution',
        path_model=args.path_model,gaussian_energy_order=args.order,spatial_subdivisions=args.subdivisions)
    (out/'rates.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
