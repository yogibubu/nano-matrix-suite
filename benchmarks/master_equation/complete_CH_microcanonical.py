"""Recover the microcanonical spectrum of the qualified 512-pair CH model."""
import os
from pathlib import Path
import sys,subprocess,hashlib,argparse,time
from dataclasses import replace
assert subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()=='Mac Studio di Vincenzo'
base=(Path(os.environ['MATRIX_ME_RUN_ROOT'])/'molecular');job=base/'complete_rates_input';sys.path.insert(0,str(job/'runtime'))
from extend_oh_ch3oh_revdsd_statistical_rates import context
parser=argparse.ArgumentParser();parser.add_argument('--shard',type=int,required=True);parser.add_argument('--stanton-adjusted',action='store_true');a=parser.parse_args();assert 0<=a.shard<4
c=context(job)
if a.stanton_adjusted:
 from molecular_barrier_controls import adjusted_CH_context
 c=adjusted_CH_context(job,c)
import numpy as np
from scipy.interpolate import PchipInterpolator
from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
from matrix_kinetics.switched_continuation import SwitchedPathContinuation
from matrix_rovib.statistical_convolution import convolve_discrete_measure
source_root=job/'output/CH_revdsd_Stanton_advanced_20261031';z=np.load(source_root/'LAM_spectra.npz');out=base/'output/master_equation'/('CH_stanton_adjusted' if a.stanton_adjusted else 'CH_complete_microcanonical');out.mkdir(exist_ok=True)
identity=hashlib.sha256(Path(__file__).read_bytes()+(source_root/'plan.json').read_bytes()+(job/'output/CH_revdsd_HDC_spectral_tail_20261031/TS_R3.npz').read_bytes()).hexdigest();target=out/('shard_'+str(a.shard)+'.npz');E=c['E'];de=float(E[1]-E[0]);N=len(E);delta=np.zeros_like(c['table'][:,:2]);last=-1
if target.exists():
 cache=np.load(target)
 if str(cache['identity'])!=identity:raise ValueError('preserved microcanonical source/driver identity changed')
 delta=cache['delta'];last=int(cache['last_index']);print('RESUME shard',a.shard,'last',last,flush=True)
grid=c['grid'];x=c['x'];puregrid=grid(np.r_[x,0.],8);prob=c['probabilities'];scale=c['scale'];gaps=z['gaps_cm'];t0=time.monotonic()
for index in range(a.shard,512,4):
 if index<=last:continue
 if index:
  pair=z['pair_indices'][index];energy=float(z['pair_energies_cm'][index]);shift=gaps[:,0,pair[0]]+gaps[:,1,pair[1]]-energy;Ep=E-energy
  for j in range(len(c['A'])):
   values=c['values'][:,j]+shift;floor=max(float(values[0]),float(values[-1]),c['data']['origin']);p=prob(puregrid,PchipInterpolator(x,values)(puregrid),Ep,scale);p[Ep<=floor]=0.
   old=convolve_discrete_measure(c['table'][j,0],de,np.array([energy]),np.ones(1),algorithm='positive_direct')[:N];delta[j,0]+=p-old
   if c['core_valid'][j]:
    path=replace(c['path'],adiabatic_potential_cm=values);core=ActionEquivalentEckartCore(float(c['A'][j]),float(c['B'][j]),float(c['C'][j]));joined=SwitchedPathContinuation(path,core);gx=grid(np.r_[x,0.,-np.array(joined.windows[0]),joined.windows[1]],8);p=prob(gx,joined.potential(gx),Ep,scale);p[Ep<=floor]=0.
   old=convolve_discrete_measure(c['table'][j,1],de,np.array([energy]),np.ones(1),algorithm='positive_direct')[:N];delta[j,1]+=p-old
 if (index//4+1)%8==0 or index>=508:
  tmp=target.with_suffix('.tmp')
  with tmp.open('wb') as f:np.savez_compressed(f,identity=np.array(identity),last_index=index,delta=delta,source_evaluations=0)
  tmp.replace(target);print('SHARD',a.shard,'PAIR',index,'elapsed_s',time.monotonic()-t0,flush=True)
print('SHARD COMPLETE',a.shard,flush=True)
