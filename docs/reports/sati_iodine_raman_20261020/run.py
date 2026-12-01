"""Published-constant 127I2 harmonic Raman benchmark; no QC jobs and no fitting.

Run from the software repository root. Independent Gauss-Hermite quadrature
is a third amplitude reference, rather than a third use of the native recurrence.
"""
from pathlib import Path
import sys,json,time,hashlib
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(p.resolve()) for p in (ROOT/'packages').glob('*/src')]
import numpy as np
from scipy.special import roots_hermite
from scipy.constants import physical_constants
from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM,CM_PER_HARTREE
from matrix_trinity import ESALCHarmonicState,harmonic_vibronic_from_esalc,harmonic_resonance_raman
from matrix_trinity.vibronic_workflow import vibronic_json_value
HERE=Path(__file__).resolve().parent
# Huber-Herzberg constants as tabulated by NIST, 127I2; SI isotope mass.
constants=dict(isotope_mass_u=126.904473,ground_omega_cm=214.502,excited_omega_cm=125.697,
    ground_omega_x_cm=.6147,excited_omega_x_cm=.7642,ground_r_angstrom=2.6663,
    excited_r_angstrom=3.0247,electronic_Te_cm=15769.01)
bohr_angstrom=physical_constants['Bohr radius'][0]*1e10
metric=2/constants['isotope_mass_u']
def state(w,r,label):
    force=(w/HESSIAN_EIGENVALUE_TO_CM)**2/metric
    return ESALCHarmonicState([[force]],[[metric]],[r/bohr_angstrom],'I2-bond-length-bohr',label=label)
initial=state(constants['ground_omega_cm'],constants['ground_r_angstrom'],'X1Sigma_g+')
final=state(constants['excited_omega_cm'],constants['excited_r_angstrom'],'B3Pi_0u+')
model=harmonic_vibronic_from_esalc(initial,final,electronic_gap_cm=constants['electronic_Te_cm'],transition_dipole_au=[1,0,0],pes_model='AH')
# Effective constant dipole is a unit normalization, NOT a computed iodine SOC dipole.
laser=np.linspace(16500,20000,71);common=dict(operator='FC',gamma_cm=100.,maximum_final_quanta=5,maximum_class=1,workers=1)
results={};times={}
for name,kw in [('TI',dict(maximum_intermediate_quanta=100)),('TI_refined',dict(maximum_intermediate_quanta=140)),
                ('TD_coarse',dict(method='TD',time_step_fs=.5,time_points=4097)),('TD_fine',dict(method='TD',time_step_fs=.25,time_points=8193))]:
    start=time.perf_counter();results[name]=harmonic_resonance_raman(model,laser,**common,**kw);times[name]=time.perf_counter()-start
    (HERE/(name+'.json')).write_text(json.dumps(vibronic_json_value(results[name]),separators=(',',':'),allow_nan=False)+'\n')
# Independent polynomial Gauss-Hermite integration of normalized oscillator functions.
a=float(np.sqrt(model.final_frequencies_cm[0]/model.initial_frequencies_cm[0])*model.mode_map[0,0]);d=float(model.final_shift_dimensionless[0])
center=-a*d/(1+a*a);scale=np.sqrt(2/(1+a*a));nodes,weights=roots_hermite(128)
x=center+scale*nodes;y=a*x+d

def normalized_polynomials(points,maximum):
    output=np.empty((maximum+1,len(points)));output[0]=1
    if maximum:output[1]=np.sqrt(2)*points
    for n in range(1,maximum):output[n+1]=np.sqrt(2/(n+1))*points*output[n]-np.sqrt(n/(n+1))*output[n-1]
    return output
left=normalized_polynomials(x,5);right=normalized_polynomials(y,140)
prefactor=np.sqrt(abs(a)/np.pi)*scale*np.exp(-d*d/(2*(1+a*a)))
overlaps=prefactor*(left*weights)@right.T
energies=model.origin_cm+model.final_frequencies_cm[0]*np.arange(141)
quad=np.zeros_like(results['TI']['polarizability_au'])
for row,v in enumerate(range(1,6)):
    product=overlaps[v]*overlaps[0]
    quad[:,row,0,0]=CM_PER_HARTREE*np.sum(product[None,:]*(1/(energies[None,:]-laser[:,None]-100j)+1/(energies[None,:]+laser[:,None]-v*constants['ground_omega_cm']+100j)),axis=1)
reference=results['TI_refined']['polarizability_au'];normalization=float(np.max(np.linalg.norm(reference,axis=(-2,-1))))
errors={name:float(np.max(np.linalg.norm(r['polarizability_au']-reference,axis=(-2,-1)))) for name,r in results.items()}
errors['independent_Gauss_Hermite']=float(np.max(np.linalg.norm(quad-reference,axis=(-2,-1))))
shifts=[dict(final_v=n,harmonic_cm=n*constants['ground_omega_cm'],reference_Dunham_cm=n*constants['ground_omega_cm']-constants['ground_omega_x_cm']*n*(n+1),
    harmonic_minus_reference_cm=constants['ground_omega_x_cm']*n*(n+1)) for n in range(1,6)]
summary=dict(system='127I2, X/B local harmonic model',constants=constants,origin_cm=model.origin_cm,
    dimensionless_displacement=model.final_shift_dimensionless.tolist(),mode_map=model.mode_map.tolist(),
    laser_points=len(laser),external_Raman_channels=5,temperature_K=0.,gamma_amplitude_HWHM_cm=100.,
    timings_s=times,maximum_tensor_norm_au=normalization,maximum_tensor_errors_au=errors,
    relative_maximum_tensor_errors={k:v/normalization for k,v in errors.items()},
    TD_refinement_error_ratio=errors['TD_fine']/errors['TD_coarse'],band_positions=shifts,
    source_url='https://webbook.nist.gov/cgi/cbook.cgi?ID=C7553562&Mask=1000',
    source_description='Huber-Herzberg diatomic-constant compilation, 127I2 X/B entries; reference shifts derived from reported omega_e and omega_e x_e, not digitized experimental sticks',
    primary_Raman_reference='Kiefer and Bernstein, J. Mol. Spectrosc. 43, 366 (1972)',
    physical_scope='published-constant harmonic molecular model, not a QC prediction or a measured excitation-profile reproduction; effective unit transition dipole and specified broadening; no fitted or molecule-specific solver terms',
    omitted_physics=['anharmonic level spacings and wavefunctions','rotation','other electronic states','coordinate-dependent SOC transition dipole','measured state-specific predissociation lifetimes'],
    external_program_comparison=False,experimental_intensity_comparison=False,
    producer='native ESALC/Wilson GF; one bond-length coordinate',
    provenance=model.provenance,source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'packages/matrix-trinity/src/matrix_trinity').glob('vibronic_*.py')})
(HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(HERE/'independent_quadrature.json').write_text(json.dumps(vibronic_json_value(dict(polarizability_au=quad,overlaps=overlaps)),separators=(',',':'))+'\n')
request=dict(schema='matrix.sati.resonance_raman_request.v1',initial=dict(force_constants_hartree=initial.force_constants_hartree,metric_inverse_amu=initial.metric_inverse_amu,reference_esalc=initial.reference_esalc,coordinate_identity=initial.coordinate_identity),
    surfaces=[dict(final=dict(force_constants_hartree=final.force_constants_hartree,metric_inverse_amu=final.metric_inverse_amu,reference_esalc=final.reference_esalc,coordinate_identity=final.coordinate_identity),electronic_gap_cm=constants['electronic_Te_cm'],transition_dipole_au=[1,0,0],pes_model='AH')],laser_wavenumbers_cm=laser.tolist(),raman={**common,'maximum_intermediate_quanta':140})
(HERE/'request.json').write_text(json.dumps(vibronic_json_value(request),indent=2)+'\n')
print(json.dumps(summary,indent=2))
