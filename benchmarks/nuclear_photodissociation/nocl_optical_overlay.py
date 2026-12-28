"""Constant-FC optical overlay on archived NOCl scalar nuclear correlations.

The vertical energy and E1 moment are from the authorized Gaussian point.
Nuclear shapes remain the frozen public hybrid field; no experimental peak
is fitted. This is an isotropic scalar-J=0 model estimate, not a resolved
J=0 to J=1 calculation or an HT/dipole-surface calculation.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.constants import physical_constants
from scipy.linalg import eigh
from scipy.signal import find_peaks
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_sparks.continuum.fedvr import FiniteElementDVR
from matrix_sparks.nuclear_continuum import nuclear_density_from_correlation,photodissociation_cross_section
from nocl_public_field import NOClPublicField

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('run_directory');parser.add_argument('--optical',default='optical/nocl_optical_reference.fchk')
args=parser.parse_args();folder=Path(args.run_directory);fchk=Path(args.optical)
b=_read_fchk_blocks(fchk);scalars=np.asarray(b['ETran scalars'],int);count=int(scalars[0]);target=int(scalars[4])
if target!=1 or count<6:raise ValueError('The authorized state-one six-root audit is required')
rows=np.asarray(b['ETran state values'])[:16*count].reshape(count,16)
mu=rows[target-1,1:4];strength=float(np.dot(mu,mu));gap=float(b['Total Energy']-b['SCF Energy'])
xyz=np.asarray(b['Current cartesian coordinates']).reshape(3,3);normal=np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0]);normal/=np.linalg.norm(normal)
normal_fraction=float(abs(np.dot(mu,normal))**2/strength)
if normal_fraction<.999:raise ValueError('The selected transition is not perpendicular to the molecular plane')
f=NOClPublicField('nocl_public_model.json');p=f.data['s1_maps'];R=p['R_reference_bohr'];r=p['r_reference_bohr'];x=np.cos(np.deg2rad(p['angle_reference_degrees']))
v0=float(f.ground(R,r,x));v1=float(f.no_potential(r)+f.interaction_operators(r,x)[0]);shift=gap-(v1-v0)
run=json.loads((folder/'nocl_product_td.json').read_text());a=np.load(folder/'nocl_product_td.npz');t=a['times_au'];c=a['correlation'];e0=run['initial_energy_hartree']
hartree_eV=physical_constants['Hartree energy in eV'][0];bohr_cm=physical_constants['Bohr radius'][0]*100
relative=a['photons_eV'];photon=relative+shift*hartree_eV
rb=FiniteElementDVR(np.linspace(0,1.5,run['configuration'].get('internal_elements',6)+1),order=8);rgrid=rb.nodes[:-1]+1.5
NO=eigh(rb.kinetic()[:-1,:-1]/(f.data['mass_r_amu']*f.amu)+np.diag(f.no_potential(rgrid)),eigvals_only=True)[0]
record=dict(model='constant FC scalar-J=0 nuclear response with isotropic E1 average',
 gaussian_fchk_sha256=hashlib.sha256(fchk.read_bytes()).hexdigest(),target_state=target,
 symmetry_assignment='lowest singlet A-double-prime, verified from Gaussian log',vertical_energy_eV=gap*hartree_eV,
 transition_dipole_au=mu.tolist(),dipole_strength_au=strength,out_of_plane_strength_fraction=normal_fraction,
 oscillator_strength_length_gauge=(2/3)*gap*strength,reference_ground_potential_hartree=v0,
 reference_excited_potential_hartree=v1,excited_constant_shift_hartree=shift,
 predicted_D0_cm=(NO+shift-e0)*f.cm,experimental_peak_used_for_calibration=False,
 coordinate_shape_source=f.data['definition'],nuclear_run_configuration_sha256=run['configuration_sha256'],
 proper_total_J_sectors_included=False,dipole_coordinate_derivatives_included=False,
 source_norm_preserved=run['initial_norm'],resolution_checks=[])
outputs={}
for sigma in [.01,.025,.05,.1]:
 damped=c*np.exp(-.5*(sigma/hartree_eV*t)**2)
 density=nuclear_density_from_correlation(t,damped[:,None],e0+relative/hartree_eV)[:,0]
 cross=photodissociation_cross_section(photon/hartree_eV,strength*density,polarization_factor=1/3)*bohr_cm**2
 label=str(sigma).replace('.','p');outputs['density_'+label]=density;outputs['cross_section_'+label]=cross
 indices,_=find_peaks(cross,prominence=max(cross)*.005)
 record['resolution_checks'].append(dict(gaussian_sigma_eV=sigma,tail_fraction=float(abs(damped[-1])/run['initial_norm']),
   cross_section_peak_cm2=float(max(cross)),peak_energies_eV=photon[indices].tolist(),
   peak_wavelengths_nm=(1239.841984/photon[indices]).tolist(),minimum_density=float(min(density))))
np.savez(folder/'fc_optical_overlay.npz',photons_eV=photon,relative_photons_eV=relative,**outputs)
(folder/'fc_optical_overlay.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
