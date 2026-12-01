"""Reconstruct acetic-acid IR from one Gaussian field and its FCHK properties."""

import json
import re
from pathlib import Path
from itertools import permutations
import numpy as np
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import _read_fchk_blocks, lower_to_symmetric
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, rectilinear_coriolis_metric_second, solve_sonic_gvpt2
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives, modal_property_derivatives_from_packed_mass_weighted, sonic_gvpt2_spectrum, _curvilinear_basis_moments_by_order
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes, _fundamental_polyad_spectrum_states
from benchmarks.trinity_esalci_acetic_uracil_d3bj.compare import MASSES
from benchmarks.trinity_esalci_acetic_uracil_d3bj.three_hessian_punch import _pair_rotation, read_punch, modal_force_constants
from benchmarks.trinity_esalci_acetic_uracil_d3bj.punch_checkpoint_validation import read_hex_checkpoint_dump
from benchmarks.trinity_esalci_acetic_uracil_d3bj.external_gdv_comparison import parse_gdv
r=Path(__file__).resolve().parent/'acetic_acid/reference'; folder=r.parent
atom=read_gaussian_fchk(r/'gdv_anharm.fchk'); blocks=_read_fchk_blocks(r/'gdv_anharm.fchk'); masses=np.array([MASSES[int(z)] for z in atom.atomic_numbers]); n=3*len(masses)-6
from benchmarks.trinity_esalci_acetic_uracil_d3bj.gdv_field_validation import _gdv_field, _mode_phase_transport
freq,f3,f4 = _gdv_field(r/'gdv_anharm.log')
order = np.argsort(freq)
freq = freq[order]
f3 = f3[np.ix_(order, order, order)]
f4 = f4[np.ix_(order, order, order, order)]
if np.max(abs(freq-np.asarray(atom.harmonic_frequencies_cm)))>1e-3:
 raise ValueError('Gaussian log and FCHK have different harmonic references')
gamma=np.sqrt(freq*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
v=np.asarray(atom.normal_modes).reshape(n,3*len(masses)).T / np.sqrt(atom.reduced_masses_amu)[None,:] / gamma[None,:]
points=read_punch(r/'pes_punch5.dat',len(masses))[:1+2*n]
_,punch_f3,_=modal_force_constants(points,masses,force_constant_cutoff_au=3.707425249075197e-5)
printed_to_punch=_mode_phase_transport(f3,punch_f3)
punch_vectors=[]
for k in range(n):
 plus,minus=points[1+2*k:3+2*k]
 rotation=_pair_rotation(points[0],(plus['coordinates']+minus['coordinates'])/2)
 punch_vectors.append(((plus['coordinates']-minus['coordinates'])@rotation.T/(2*.01/BOHR_TO_ANGSTROM)).ravel()/gamma[k])
punch_vectors=np.column_stack(punch_vectors)
new_geo=np.asarray(atom.cartesian_coordinates_bohr).reshape(-1,3)
punch_to_new_rotation=_pair_rotation(points[0],new_geo)
punch_vectors=np.einsum('aik,ij->ajk',punch_vectors.reshape(len(masses),3,n),punch_to_new_rotation).reshape(3*len(masses),n)
gauge_overlap=(punch_vectors*gamma[None,:]).T@(np.repeat(masses,3)[:,None]*(v*gamma[None,:]))
punch_to_new=np.sign(np.diag(gauge_overlap))
if np.min(abs(np.diag(gauge_overlap)))<0.95:
 raise ValueError('Gaussian jobs do not share a stable modal gauge')
force_phase=printed_to_punch*punch_to_new
f3=np.einsum('ijk,i,j,k->ijk',f3,force_phase,force_phase,force_phase)
f4=np.einsum('ijkl,i,j,k,l->ijkl',f4,force_phase,force_phase,force_phase,force_phase)
old=read_gaussian_fchk(r/'reference.fchk')
old_geo=np.asarray(old.cartesian_coordinates_bohr).reshape(-1,3)
old_freq,old_modes=_eckart_projected_cartesian_modes(lower_to_symmetric(old.cartesian_hessian_lower),old_geo,masses,3)
orientation=_pair_rotation({'coordinates':old_geo},new_geo)
old_modes=np.einsum('aik,ij->ajk',old_modes.reshape(len(masses),3,n),orientation).reshape(3*len(masses),n)
overlap=old_modes.T@(np.repeat(masses,3)[:,None]*(v*gamma[None,:]))
print('mode overlap min',np.min(abs(np.diag(overlap))),flush=True)
metric_first=np.zeros((n,n,n))
metric_second=rectilinear_coriolis_metric_second(new_geo,masses,v*gamma[None,:])
field=SonicVPT2Input(harmonic_sonic=np.diag((freq/HESSIAN_EIGENVALUE_TO_CM)**2),cubic_sonic=f3*np.einsum('i,j,k->ijk',gamma,gamma,gamma)/CM_PER_HARTREE,quartic_sonic=f4*np.einsum('i,j,k,l->ijkl',gamma,gamma,gamma,gamma)/CM_PER_HARTREE,metric_sonic=np.eye(n),metric_first_sonic=metric_first,metric_second_sonic=metric_second,pseudopotential_cm=0.,quartic_coverage='semidiagonal')
d0=np.asarray(blocks['Dipole Derivatives']).reshape(3*len(masses),3).T
raw=np.asarray(blocks['Dipole Derivatives num derivs']).reshape(2*n,3*len(masses),3).transpose(0,2,1)
d1=d0@v
numeric_d1=np.asarray(blocks['Dipole Moment num derivs']).reshape(2*n,3)[:n]
mass_weighted_d1=d1.T*gamma[:,None]
phase=np.sign(np.sum(numeric_d1*mass_weighted_d1,axis=1))
if np.any(phase==0) or np.max(np.linalg.norm(
    numeric_d1-phase[:,None]*mass_weighted_d1,axis=1
)/(np.linalg.norm(numeric_d1,axis=1)+1e-30))>1e-6:
 raise ValueError('numerical dipole derivatives cannot be phase aligned')
# The numerical first derivatives use the displacement phases saved by L716;
# the harmonic FCHK eigenvectors can independently reverse individual modes.
raw[:n]*=phase[:,None,None]
d2_directional=np.stack([raw[k]@v/gamma[k] for k in range(n)],axis=2)
d2_asymmetry=float(np.max(np.linalg.norm(
    d2_directional-d2_directional.swapaxes(1,2),axis=0)))
if d2_asymmetry>1e-4:
 raise ValueError('phase-aligned dipole Hessian is not symmetric')
d2=.5*(d2_directional+d2_directional.swapaxes(1,2))
d3=np.zeros((3,n,n,n))
for k in range(n):
 for i in range(n):
  value=(raw[n+k]@v[:,i])/gamma[k]**2
  for indices in set(permutations((i,k,k))): d3[(slice(None),*indices)]=value
# The FCHK numerical-derivative table is rounded.  The RWF 719 property
# block retains the original D1/D2/D3 of this exact Gaussian job.
checkpoint=read_hex_checkpoint_dump(
 Path(__file__).resolve().parents[2]/'tests/data/trinity_acetic_gdv_anharm_rwf719_hex.txt',719)
property_count=1+n+n*(n+1)//2+n*(n+1)*(n+2)//6
property_block=checkpoint[-3*property_count:].reshape(property_count,3)
source_dipole=property_block[0]
target_dipole=np.asarray(blocks['Dipole Moment'])
angle=np.arctan2(source_dipole[1],source_dipole[0])-np.arctan2(target_dipole[1],target_dipole[0])
property_rotation=np.eye(3)
property_rotation[:2,:2]=[[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]]
if np.linalg.norm(property_rotation@source_dipole-target_dipole)>1e-8:
 raise ValueError('RWF property block and FCHK have different dipole references')
source_first=property_rotation@property_block[1:1+n].T
property_phases=np.sign(np.sum(source_first*d1,axis=0))
if np.any(property_phases==0):
 raise ValueError('RWF modal property phase is ambiguous')
dipole=modal_property_derivatives_from_packed_mass_weighted(
 property_block,freq,property_rotation=property_rotation,mode_signs=property_phases)
if np.max(abs(dipole.first-d1))>1e-7:
 raise ValueError('RWF and FCHK harmonic property derivatives disagree')
d1,d2,d3=dipole.first,dipole.second,dipole.third
print('tensor norms',np.linalg.norm(d1),np.linalg.norm(d2),np.linalg.norm(d3),flush=True)
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR
print('harmonic intensity', .5*IR_TRANSITION_FACTOR*freq*np.sum(d1*d1,axis=0),flush=True)
print('fchk harmonic intensity',atom.ir_intensities_km_mol,flush=True)
result=solve_sonic_gvpt2(field,max_quanta=2,max_states=600,resonance_policy='gdv',fermi_basis_policy='tars_auto',dd_window_cm=100)
print('solved',len(result.states),flush=True)
spec=sonic_gvpt2_spectrum(_fundamental_polyad_spectrum_states(result),dipole=dipole,field=field,transition_order='second')
for label,deriv in [('d1-only',SonicPropertyDerivatives(d1,np.zeros_like(d2),np.zeros_like(d3))),('d1d2',SonicPropertyDerivatives(d1,d2,np.zeros_like(d3)))]:
 check=sonic_gvpt2_spectrum(_fundamental_polyad_spectrum_states(result),dipole=deriv,field=field,transition_order='second')
 print(label,np.round(np.real(check.ir_intensities_km_mol[1:19]),3),flush=True)
print('spectrum near 1825',[(i,round(float(e),2),round(float(np.real(spec.ir_intensities_km_mol[i])),2),spec.states[i]) for i,e in enumerate(spec.transition_energies_cm) if abs(e-1825)<100],flush=True)
print('spectrum strong',[(i,round(float(e),2),round(float(np.real(spec.ir_intensities_km_mol[i])),2),spec.states[i]) for i,e in enumerate(spec.transition_energies_cm) if np.real(spec.ir_intensities_km_mol[i])>100],flush=True)
ref=parse_gdv(r/'gdv_anharm.log')
print('freq fundamental ir: trinity / Gaussian (diagnostic index order)',flush=True)
for k,row in enumerate(ref):
 print(k+1,round(float(result.fundamentals_cm[k]),4),round(float(row['fundamental_cm']),4),round(float(spec.ir_intensities_km_mol[k+1].real),4),round(float(row['ir_km_mol']),4),flush=True)

# A polyad root can be stored after the fundamental indices.  Match the
# transition spectrum to the solved fundamental *energy*, not array position.
from scipy.optimize import linear_sum_assignment
energies=np.asarray(spec.transition_energies_cm,dtype=float)
cost=np.abs(np.asarray(result.fundamentals_cm)[:,None]-energies[None,:])
cost[:,0]=1e6
rows,columns=linear_sum_assignment(cost)
if np.max(cost[rows,columns])>1e-5:
 raise ValueError('fundamental root could not be located in the polyad spectrum')
bands=[]
for k,j in sorted(zip(rows,columns)):
 gaussian=ref[k]
 bands.append(dict(mode=int(k+1),gaussian_mode=int(gaussian['gdv_mode']),
                   spectrum_state_index=int(j),
                   gaussian_frequency_cm=gaussian['fundamental_cm'],
                   trinity_frequency_cm=float(result.fundamentals_cm[k]),
                   gaussian_ir_km_mol=gaussian['ir_km_mol'],
                   trinity_ir_km_mol=float(spec.ir_intensities_km_mol[j].real),
                   trinity_ir_second_order_km_mol=float(
                       spec.ir_intensity_orders_km_mol[:, j].sum().real)))
moment_section=(r/'gdv_anharm.log').read_text().split(
    '### DEPERTURBED TRANSITIONS MOMENTS ###',1)[1].split(
    'Electric dipole : Overtones',1)[0]
gaussian_moments=np.array([
    [float(value.replace('D','E')) for value in re.findall(
        r'[+-]?\d+\.\d+D[+-]\d+',line)]
    for line in moment_section.splitlines() if re.match(r'\s*\d+\(1\)',line)
])
# Gaussian prints the symmetry-ordered A modes, while the benchmark uses
# the ascending-frequency H ordering.  This A index for each H mode is
# printed in the same log's H/A equivalency table.
h_to_a=[18,12,17,11,16,10,9,15,8,7,6,5,14,4,3,13,2,1]
if gaussian_moments.shape!=(n,3):
 raise ValueError('Gaussian deperturbed fundamental moments are incomplete')
basis_moments=sum(_curvilinear_basis_moments_by_order(result,dipole,3,field))
moment_norm_differences=[]
for k,a_index in enumerate(h_to_a):
 state=tuple(int(i==k) for i in range(n))
 ours=np.linalg.norm(basis_moments[result.states.index(state)])
 gaussian=np.linalg.norm(gaussian_moments[a_index-1])
 moment_norm_differences.append(float(ours-gaussian))
isolated_band=next(band for band in bands if abs(band['gaussian_frequency_cm']-991.8291)<1e-3)
isolated_mode=isolated_band['mode']-1
if (abs(isolated_band['trinity_ir_km_mol']-isolated_band['gaussian_ir_km_mol'])>1e-3
        or abs(moment_norm_differences[isolated_mode])>1e-6):
 raise ValueError('isolated acetic-acid transition moment fails same-job Gaussian identity')
report=dict(schema='matrix.trinity.acetic_same_job_ir.v1',
            source='one Gaussian Freq=Anharm calculation',
            property_source='same-job full-precision RWF 719 D1/D2/D3',
            field_source='same-job printed cubic and semidiagonal quartic constants',
            numerical_dipole_displacement_phases=phase.astype(int).tolist(),
            dipole_second_derivative_max_asymmetry_au=d2_asymmetry,
            harmonic_ir_max_difference_km_mol=float(np.max(abs(
                .5*IR_TRANSITION_FACTOR*freq*np.sum(d1*d1,axis=0)
                -np.asarray(atom.ir_intensities_km_mol)))),
            maximum_abs_frequency_difference_cm=max(abs(x['trinity_frequency_cm']-x['gaussian_frequency_cm']) for x in bands),
            maximum_abs_ir_difference_km_mol=max(abs(x['trinity_ir_km_mol']-x['gaussian_ir_km_mol']) for x in bands),
            maximum_abs_ir_second_order_difference_km_mol=max(abs(
                x['trinity_ir_second_order_km_mol']-x['gaussian_ir_km_mol']) for x in bands),
            deperturbed_fundamental_moment_norm_differences_au=moment_norm_differences,
            maximum_abs_deperturbed_moment_norm_difference_au=max(map(abs,moment_norm_differences)),
            isolated_991p829_ir_difference_km_mol=float(
                isolated_band['trinity_ir_km_mol']-isolated_band['gaussian_ir_km_mol']),
            isolated_991p829_moment_norm_difference_au=moment_norm_differences[isolated_mode],
            bands=bands)
if report['maximum_abs_frequency_difference_cm'] > 0.02:
 raise ValueError('acetic-acid same-job polyad frequencies disagree with Gaussian')
if report['maximum_abs_ir_difference_km_mol'] > 1e-3:
 raise ValueError('acetic-acid same-job polyad intensities disagree with Gaussian')
(folder/'same_job_ir_validation.json').write_text(json.dumps(report,indent=2)+'\n')
print('same-job comparison',report['maximum_abs_frequency_difference_cm'],report['maximum_abs_ir_difference_km_mol'])
