"""Compare signed channel-current distributions without clipping or refitting."""
import json
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants

HeV=physical_constants['Hartree energy in eV'][0]
folders=['outgoing_fine24_eta005','outgoing_fine24_eta0025']
records=[];profiles=[];means=[];distances=[]
bins=np.linspace(0,7,351);centers=.5*(bins[1:]+bins[:-1])
for folder in folders:
 root=Path(folder)
 with np.load(root/'product_channels.npz') as q:
  photons=q['photon_eV'];e=q['threshold_hartree']*HeV
  current=q['partial_currents'];totals=q['total_currents'];e0=float(q['initial_energy_hartree'])*HeV
 rd=json.loads((root/'outgoing_flux.json').read_text())
 pr=json.loads((root/'product_channels.json').read_text())
 hist=np.zeros((current.shape[0],len(photons),len(centers)))
 probability=np.zeros_like(current);mean=np.zeros((current.shape[0],len(photons)))
 negative=np.zeros_like(mean);coverage=np.zeros_like(mean)
 for surface in range(current.shape[0]):
  for ie,photon in enumerate(photons):
   tker=photon+e0-e;opened=tker>0
   weights=np.where(opened,current[surface,ie],0.)
   net=weights.sum()
   if net<=0:raise ValueError('Nonpositive net open-channel current')
   probability[surface,ie]=weights/net
   negative[surface,ie]=-weights[weights<0].sum()/net
   coverage[surface,ie]=net/totals[surface,ie]
   hist[surface,ie]=np.histogram(tker,bins,weights=weights/net)[0]
   mean[surface,ie]=weights@tker/net
 tv=.5*np.abs(probability-probability[-1:]).sum(axis=-1)
 # Independent diagnostic: attenuation expected for uncoupled free channels.
 # It is tested against actual currents, never imposed as a correction.
 amu=physical_constants['atomic mass constant'][0]/physical_constants['electron mass'][0]
 mh,mo=1.00782503223,15.99491461957
 mass=mh*(mo+mh)/(mo+2*mh)*amu
 eta=rd['energy_hwhm_eV'];radius=np.array(rd['surfaces_bohr'])
 attenuation_error=np.zeros((len(radius)-1,len(photons)))
 for ir in range(len(radius)-1):
  for ie,photon in enumerate(photons):
   tker=photon+e0-e;opened=tker>0
   wave_number=np.sqrt(2*mass*(tker+1j*eta)/HeV)
   predicted=current[ir,ie]*np.exp(-2*wave_number.imag*(radius[ir+1]-radius[ir]))
   actual=current[ir+1,ie]
   attenuation_error[ir,ie]=np.sum(abs((predicted-actual)[opened]))/np.sum(abs(actual[opened]))
 profiles.append(hist);means.append(mean);distances.append(probability)
 records.append(dict(folder=folder,energy_hwhm_eV=rd['energy_hwhm_eV'],
  polynomial_convergence_observed=rd['diagnostics']['convergence_observed'],
  all_open_internal_states_covered=pr['all_open_internal_states_covered'],
  surfaces_bohr=rd['surfaces_bohr'],open_channel_net_flux_fraction=coverage.tolist(),
  free_uncoupled_channel_transport_relative_L1_error=attenuation_error.tolist(),
  negative_partial_current_fraction=negative.tolist(),mean_translational_energy_eV=mean.tolist(),
  half_L1_signed_distribution_difference_from_outer_surface=tv.tolist()))
width_difference=.5*np.abs(distances[1]-distances[0]).sum(axis=-1)
report=dict(photon_eV=photons.tolist(),records=records,
 half_L1_signed_distribution_difference_on_halving_width=width_difference.tolist(),
 mean_translational_energy_change_on_halving_width_eV=(means[1]-means[0]).tolist(),
 normalization='Each signed open-channel distribution divided by its own net open current. No negative current is clipped.',
 interpretation='Surface and energy-width diagnostics in coupled internal channels, not accepted final OH(v,N) branching fractions. Finite imaginary energy introduces a bulk sink; signed currents can indicate nonasymptotic extraction or backflow.')
Path('water_product_distribution_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez_compressed('water_product_distribution_comparison.npz',translational_energy_eV=centers,
 photon_eV=photons,signed_binned_distributions=np.array(profiles),mean_energy_eV=np.array(means))
print(json.dumps(report,indent=2))
