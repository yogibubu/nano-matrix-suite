import sys,json,socket
from pathlib import Path
import numpy as np
from dataclasses import replace,asdict
root=Path('/Users/vincenzobarone/CodexRuns/vrc-tst-20261105');assert socket.getfqdn().lower()=='mac-2.homenet.telecomitalia.it';sys.path[:0]=[str(p)for p in(root/'packages').glob('*/src')]
from matrix_architect.capture_batch import FrozenCaptureInteraction
from matrix_chem import read_oracle_sonic_contract
from matrix_smith import read_gic_definition_from_xyzin
from matrix_kinetics import compile_oracle_smith_surfaces
from matrix_kinetics.vrc_resolved import resolved_surface_flux,thermal_resolved_statistics
base=root/'oh_methanol/electronic_completion/frozen_energy';f=FrozenCaptureInteraction(json.loads((base/'qualified_implementation_bound/model.json').read_text()));q=json.loads((base/'qualified_implementation_bound/qualification.json').read_text());assert q['potential_id']==f.potential_id and q['implementation_id']==f.implementation_id
req=json.loads((root/'oh_methanol/public_command/request.json').read_text());binding=compile_oracle_smith_surfaces(read_oracle_sonic_contract(req['coordinate_file']),read_gic_definition_from_xyzin(req['coordinate_file']),req['masses_amu'],[5.5]);engine=binding.engine(f,potential_id=f.potential_id,rotationally_invariant=True,batch_size=1024,workers=1,cache_directory=base/'qualified_quadrature_cache');temps=[200.,300.,500.];surface=binding.surfaces[0]
r=resolved_surface_flux(engine,surface,np.arange(-2000.,12000.1,10.),np.arange(301),reference='fixed-surface-mathematical-flux-check',seed=393617,power=12,replicates=4,shell_order=3,angular_sampling='balanced-inertia')
a=thermal_resolved_statistics(r,*binding.fragments,temps);coarse=replace(r,energy_cm=r.energy_cm[::2],crp=r.crp[:,::2],replicate_crp=r.replicate_crp[:,:,::2],standard_error=r.standard_error[:,::2]);b=thermal_resolved_statistics(coarse,*binding.fragments,temps);jcut=replace(r,j=r.j[:201],crp=r.crp[:201],replicate_crp=r.replicate_crp[:,:201],standard_error=r.standard_error[:201]);c=thermal_resolved_statistics(jcut,*binding.fragments,temps);canonical=engine.estimate(surface,temps,seed=393617,min_power=10,max_power=16,replicates=4,relative_tolerance=.01)
report=dict(potential_id=f.potential_id,implementation_id=f.implementation_id,canonical=asdict(canonical),resolved=a,relative_difference=abs(a['mean']/canonical.rates_cm3_molecule_s-1),energy_grid_relative_change=abs(b['mean']/a['mean']-1),J200_relative_change=abs(c['mean']/a['mean']-1),scope='unrestricted fixed-surface measure identity, including negative total energies; not an entrance capture coefficient')
np.savez_compressed(base/'fixed_surface_identity.npz',energy_cm=r.energy_cm,j=r.j,crp=r.crp,replicate_crp=r.replicate_crp,standard_error=r.standard_error)
(base/'fixed_surface_identity.json').write_text(json.dumps(report,indent=2,default=lambda v:v.tolist()if isinstance(v,np.ndarray)else v.item()));print(report,flush=True)
