"""Project water outgoing currents onto coupled asymptotic internal states."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants
from matrix_sparks.continuum.fedvr import FiniteElementDVR
from matrix_sparks.nuclear_continuum import RadialFluxSurface,RadialSurfaceTrace,radial_channel_currents
from matrix_trinity.quantum_dynamics import outgoing_observation_values
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',action='store_true')
p.add_argument('--channels',default='asymptotic24_512')
p.add_argument('--observations',type=Path)
p.add_argument('--summation-order',type=int,choices=(0,2))
p.add_argument('--taper-from',type=Path)
a=p.parse_args();root=Path('..')
meta=json.loads(Path('preparation.json').read_text());c=meta['configuration']
full_fragment=meta.get('exterior',{}).get('full_fragment',False)
Hcm=physical_constants['hartree-inverse meter relationship'][0]/100
amu=physical_constants['atomic mass constant'][0]/physical_constants['electron mass'][0]
mh,mo=1.00782503223,15.99491461957;muR=mh*(mo+mh)/(mo+2*mh)*amu
Rb=np.linspace(.6,c['radius'],int(np.ceil((c['radius']-.6)/c['radial_step']))+1)
bR=FiniteElementDVR(Rb-.6,order=c['order']);R=bR.nodes[:-1]+.6
photon=np.array([9.,10.2,10.6]);cuts=meta.get('exterior',{}).get('cuts',[4.,5.,6.])
with np.load('prepared.npz') as q:e0=float(q['initial_energy'])
basis_file=Path('outgoing_inputs.npz') if Path('outgoing_inputs.npz').exists() else Path('outgoing_flux.npz')
with np.load(basis_file) as q:response_functions=q['fragment_functions']
blocks=[];energies=[];tail=[];block_maxima=[];nm=None;njtotal=2*c['angular']-1
for K in (0,1):
 with np.load(root/a.channels/f'asymptotic_K{K}.npz') as q:
  e=q['energies_hartree'];v=q['vectors'];u=q['fragment_functions'];nm=u.shape[1]
  if not full_fragment and not np.array_equal(u,response_functions):raise ValueError('Channel and response fragment bases differ')
  if full_fragment and len(u)!=len(response_functions):raise ValueError('Channel and full radial grids differ')
  block_maxima.append(float(max(e)))
  shape=(nm,c['angular']-K,4,len(e));v=v.reshape(shape)
  block=np.zeros((nm,njtotal,4,len(e)))
  left=0 if K==0 else c['angular'];block[:,left:left+shape[1],:,:]=v
  blocks.append(block.reshape(nm*njtotal*4,len(e)));energies.extend(e)
  rb=np.linspace(.8,c['radius'],int(np.ceil((c['radius']-.8)/c['radial_step']))+1)
  br=FiniteElementDVR(rb-.8,order=c['order']);r=q['fragment_radii'] if 'fragment_radii' in q.files else br.nodes[:-1]+.8
  outside=(u[r>3.4]@v.reshape(nm,-1)).reshape(-1,shape[1],4,len(e))
  tail.extend(np.sum(abs(outside)**2,axis=(0,1,2)))
channels=np.concatenate(blocks,axis=1);energies=np.array(energies);tail=np.array(tail)
if Path('traces.npz').exists():
 with np.load('traces.npz') as trace:
  surfaces=[RadialSurfaceTrace(v,d,mass=muR,transverse_shape=(len(response_functions) if full_fragment else nm,njtotal,4)) for v,d in zip(trace['values'],trace['derivatives'])]
else:
 surfaces=[RadialFluxSurface(R,bR.kinetic()[:-1,:-1]/muR,cut,(nm,njtotal,4)) for cut in cuts]
offsets=np.r_[0,np.cumsum([f.observation.shape[0] for f in surfaces])]
summation_order=meta.get('summation_order',0) if a.summation_order is None else a.summation_order
from_checkpoint=a.checkpoint or a.observations is not None
if a.summation_order is not None and not from_checkpoint:
 raise ValueError('An alternate summation requires the saved raw observations')
if from_checkpoint:
 with np.load(a.observations if a.observations is not None else 'checkpoint.npz') as q:
  state={k:q[k] for k in q.files if k not in ('previous','current')};degree=int(q['degree'])
  earlier=None
  if a.taper_from is not None:
   with np.load(a.taper_from) as z:earlier={k:z[k] for k in z.files}
  evaluated=outgoing_observation_values(state,summation_order=summation_order,taper_from=earlier)
  response=evaluated['response']*Hcm;density=-evaluated['source_response'].imag/np.pi*Hcm
 converged=False
else:
 with np.load('outgoing_flux.npz') as q:response=q['response'];density=q['density_per_hartree']
 rd=json.loads(Path('outgoing_flux.json').read_text());degree=rd['diagnostics']['degree'];converged=rd['diagnostics']['convergence_observed']
if Path('traces.npz').exists():
 values=[];derivatives=[]
 for i,f in enumerate(surfaces):
  observed=response[:,offsets[i]:offsets[i+1]].reshape(len(photon),2,len(response_functions),njtotal,4)
  if full_fragment:observed=CurvilinearSineDVR._axis(observed,2,u.T)
  values.append(observed[:,0].reshape(len(photon),-1));derivatives.append(observed[:,1].reshape(len(photon),-1))
 partials=radial_channel_currents(np.concatenate(values),np.concatenate(derivatives),mass=muR,
  channel_functions=channels).reshape(len(surfaces),len(photon),-1)
else:
 partials=np.array([f.currents(response[:,offsets[i]:offsets[i+1]],channel_functions=channels) for i,f in enumerate(surfaces)])
totals=np.array([f.currents(response[:,offsets[i]:offsets[i+1]]).sum(axis=1) for i,f in enumerate(surfaces)])
Etot=photon/physical_constants['Hartree energy in eV'][0]+e0
opened=energies[None,:]<Etot[:,None];bound=tail<1e-3
report=dict(polynomial_degree=degree,polynomial_convergence_observed=converged,from_checkpoint=from_checkpoint,response_summation_order=summation_order,
 taper_start_degree=None if a.taper_from is None else int(earlier['degree']),
 channels=len(energies),photon_eV=photon.tolist(),surfaces_bohr=cuts,
 channel_range_eV=[float(min(energies)*27.21138),float(max(energies)*27.21138)],
 selected_channel_flux_fraction=(partials.sum(axis=2)/totals).tolist(),
 compact_fragment_open_channel_flux_fraction=((partials*opened[None,:,:]*bound[None,None,:]).sum(axis=2)/totals).tolist(),
 two_arrangement_total_flux_to_density=(totals/(np.pi*density[None,:])).tolist(),
 minimum_partial_current=float(partials.min()),
 compact_fragment_criterion=dict(radial_tail_beyond_bohr=3.4,maximum_tail_probability=.001,is_bound_state_certificate=False),
 all_open_internal_states_covered=bool(min(block_maxima)>max(Etot)),
 asymptotic_block_maximum_energies_hartree=block_maxima,
 labeling='Coupled asymptotic internal eigenstates. Pure OH(v,N) labels are not imposed on mixed states.',
 scope='Selected channel currents and completeness diagnostics; final acceptance also requires matching-radius, absorber, radial and retained-basis convergence.')
suffix=('_'+a.observations.stem+'_s'+str(summation_order) if a.observations is not None else '_progress' if a.checkpoint else '')
if a.taper_from is not None:suffix+='_from'+a.taper_from.stem
np.savez_compressed('product_channels'+suffix+'.npz',photon_eV=photon,threshold_hartree=energies,
 partial_currents=partials,total_currents=totals,radial_tail_probability=tail,initial_energy_hartree=e0)
Path('product_channels'+suffix+'.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
