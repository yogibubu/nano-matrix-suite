"""Positive microcanonical assembly of all archived CH statistical sectors."""
import os
from pathlib import Path
import sys,subprocess,json,argparse
assert subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()=='Mac Studio di Vincenzo'
job=Path(os.environ['MATRIX_ME_RUN_ROOT'])/'molecular/complete_rates_input'
sys.path.insert(0,str(job/'runtime'))
from extend_oh_ch3oh_revdsd_statistical_rates import context
parser=argparse.ArgumentParser();parser.add_argument('--stanton-adjusted',action='store_true');a=parser.parse_args()
c=context(job)
if a.stanton_adjusted:
 from molecular_barrier_controls import adjusted_CH_context
 c=adjusted_CH_context(job,c)
import numpy as np
from scipy.integrate import simpson
from matrix_trinity.spectral_tail import spectral_matched_tail_factors
from matrix_trinity.statistical_partition import matched_occupation_partition
from matrix_rovib.statistical_convolution import convolve_discrete_measure
base=job.parent;out=base/'output/master_equation'/('CH_stanton_adjusted' if a.stanton_adjusted else 'CH_complete_microcanonical');source=job/'output/CH_revdsd_Stanton_advanced_20261031';spectral=job/'output/CH_revdsd_HDC_spectral_tail_20261031';de=float(c['E'][1]-c['E'][0]);N=len(c['E']);d=c['data'];beta=c['beta']
shards=[]
for shard in range(4):
 z=np.load(out/('shard_'+str(shard)+'.npz'))
 if int(z['last_index'])!=508+shard:raise ValueError('incomplete preserved shard')
 shards.append(z['delta'])
assert len({str(np.load(out/('shard_'+str(i)+'.npz'))['identity']) for i in range(4)})==1
delta=sum(shards);levels=[np.array(s['energies_cm']) for s in d['extra_spectral_sectors']];pairs=(levels[0][:,None]+levels[1][None,:]).ravel();pairs=pairs[pairs<=c['E'][-1]-d['origin']]
table=np.empty_like(c['table'])
for j in range(len(c['table'])):
 for m in range(3):table[j,m]=convolve_discrete_measure(c['table'][j,m],de,pairs,np.ones(len(pairs)),algorithm='positive_direct')[:N]
 table[j,:2]+=delta[j]
 if j%25==0:print('CH static+512-pair spectrum',j,flush=True)
if np.any(table<0):raise ValueError(('negative assembled channel probability',float(table.min())))
finite=np.einsum('s,sme->me',d['weights'].mean(axis=0),table);matched=matched_occupation_partition(d['model'],inverse_temperatures=beta,max_total_quanta=2)
L=np.load(spectral/'TS_R3.npz')['levels_cm'];tail=spectral_matched_tail_factors(d['model'],matched,L,inverse_temperatures=beta,coupled_pair=(0,1));lookup={tuple(s):i for i,s in enumerate(d['states'])};reservoir=np.zeros_like(finite)
for row,(anchor,groups) in enumerate(zip(matched['tail_anchor_states'],tail['ladders'])):
 index=lookup[tuple(anchor)];kernel=np.array([1.])
 for group in groups:
  e=group['levels_cm'];e=e[e<=de*(N-1)]
  kernel=convolve_discrete_measure(kernel,de,e,np.ones(len(e)),algorithm='positive_direct')[:N]
 kernel[0]-=1.
 for m in range(3):
  # Convolving with a tabulated measure is the resident positive spectral
  # operation; input energies are grid nodes and weights are cone counts.
  active=kernel>0
  reservoir[m]+=convolve_discrete_measure(table[index,m],de,np.arange(len(kernel))[active]*de,kernel[active],algorithm='positive_direct')[:N]
 if row%30==0:print('CH spectral tail',row,'/',len(tail['ladders']),flush=True)
crp=finite+reservoir;rotated=[]
for curve in crp:rotated.append(convolve_discrete_measure(curve,de,d['rotation_energy'],d['rotation_weights'],algorithm='positive_direct')[:N])
rotated=np.array(rotated);axis=np.arange(N)*de;delta_R=np.load(spectral/'factors_R3.npz')['reactant_change'];logD=d['logden']+np.log1p(delta_R)+beta*d['origin']-d['logvolume'];rates=np.array([2.99792458e10*np.exp(-logD)*simpson(curve[None,:]*np.exp(-beta[:,None]*axis),x=axis,axis=1) for curve in rotated])
if a.stanton_adjusted:
 thermal=np.array([simpson(table[:,:2]*np.exp(-b*axis),x=axis,axis=2) for b in beta]).transpose(1,2,0)
 independent=np.einsum('s,smt->mt',d['weights'].mean(axis=0),thermal)
 ids=[lookup[tuple(anchor)] for anchor in matched['tail_anchor_states']]
 independent+=np.einsum('amt,at->mt',thermal[ids],tail['residual_products'])
 qrot=np.exp(-beta[:,None]*d['rotation_energy'])@d['rotation_weights']
 expected=2.99792458e10*np.exp(-logD)[None,:]*independent*qrot[None,:]
else:
 previous=json.loads((spectral/'rates.json').read_text());expected=np.array(next(row for row in previous['controls'] if row['radius']==3.)['rates'])
error=rates[:2]/expected-1
print('COMPLETE CH RATES',rates,'canonical check',error,flush=True)
np.savez_compressed(out/'complete_flux.npz',energy_cm=axis,crp=rotated,temperatures_K=c['T'],rates_cm3_molecule_s=rates,reactant_log_measure=logD,reactant_ground_cm=d['origin'],channel_names=np.array(['SCT','SCTST+SCT','retained_local_SCTST']),canonical_relative_difference=error)
report=dict(barrier_reference=c.get('barrier_comparison'),temperatures_K=c['T'].tolist(),names=['SCT','SCTST+SCT','retained_local_SCTST'],rates_cm3_molecule_s=rates.tolist(),canonical_relative_difference=error.tolist(),qualified=bool(max(abs(error).ravel())<.01),SAM_states=len(d['states']),path_dependent_LAM_pairs=512,all_remaining_LAM_pairs='resident saddle spectrum',spectral_tail_levels=65,coupled_spectral_pair=[0,1],complete_LAM_and_rotation_convolution=True,source_evaluations=0,energy_reference='separated-reactant rovibronic ground',reactant_ground_cm=d['origin'])
(out/'qualification.json').write_text(json.dumps(report,indent=2)+'\n')
