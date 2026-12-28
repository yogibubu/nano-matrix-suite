"""Compare the already approved/completed l718 AH-FC runs at their actual T.

No electronic job is submitted. The same two original checkpoints provide
frequencies, modes, displacement and gap to the native harmonic owners.
"""
import hashlib
import json
from pathlib import Path
import re
import socket
from time import perf_counter
import numpy as np
from scipy import constants
from threadpoolctl import threadpool_limits
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel, harmonic_gaussian_generator
from matrix_trinity.vibronic_ti import harmonic_vibronic_ti

ROOT = Path('/local/scratch/home/enzo/matrix_jobs/vibronic_gaussian_fc_20261026')
SOURCE = Path('/home/enzo/sati_h2o_ionization_20261020')


def read_spectrum(path):
    text = path.read_text()
    if 'Normal termination' not in text:
        raise ValueError('Completed l718 record required')
    part = text[text.index('Final Spectrum'):]
    rows = [line.split() for line in part.splitlines() if re.match(
        r'^\s+[\d.]+\s+[-+\d.]+[DE][-+]\d+', line) and len(line.split()) in (2,3)]
    # TD prints both zero-temperature and finite-temperature columns on its
    # own FFT grid. Use the last (reported finite-temperature) column.
    data = np.array([[float(row[0]), float(row[-1].replace('D','E'))] for row in rows])
    if len(data)<1000 or data[-1,0]-data[0,0]<12490 or np.any(np.diff(data[:,0])<=0):
        raise ValueError('Expected the full approved spectral window')
    temperature = float(re.search(r'Temperature of simulation:\s*([\d.]+)',text)[1])
    return data, temperature


def main():
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    tick = perf_counter()
    initial, final = [read_gaussian_fchk(SOURCE/(name+'.fchk')) for name in ('h2o','h2o_plus')]
    mass = initial.masses_amu
    ui, uf = [gaussian_cartesian_modes_to_mass_weighted(d.normal_modes, mass) for d in (initial,final)]
    xi, xf = [d.cartesian_coordinates_bohr-np.average(d.cartesian_coordinates_bohr,axis=0,weights=mass)
              for d in (initial,final)]
    u, _, v = np.linalg.svd((xf*mass[:,None]).T@xi)
    rotation = u@np.diag([1.,1.,np.linalg.det(u@v)])@v
    xf = xf@rotation
    uf = np.einsum('tac,cd->tad',uf.reshape(3,3,3),rotation).reshape(3,9)
    j = uf@ui.T
    shift = (uf@(np.sqrt(mass)[:,None]*(xi-xf)).ravel())*np.sqrt(CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    model = HarmonicVibronicModel(initial.harmonic_frequencies_cm,final.harmonic_frequencies_cm,j,
        np.sqrt(final.harmonic_frequencies_cm)*shift,
        (final.total_energy_hartree-initial.total_energy_hartree)*CM_PER_HARTREE,
        np.array([1.,0.,0.]),np.zeros((3,3)))
    external = {name:read_spectrum(ROOT/f'water_fc_{name}.log') for name in ('ti','td')}
    temperature = external['ti'][1]
    if external['td'][1] != temperature:
        raise ValueError('l718 TI/TD conditions differ')
    # Native FC strengths contain no photoionization continuum matrix element.
    ti = harmonic_vibronic_ti(model,temperature_K=temperature,operator='FC',
        maximum_initial_quanta=4,maximum_final_quanta=16,maximum_class=3,
        maximum_transitions=100000,maximum_integrals=2000000,workers=4,
        minimum_strength_au2=1e-18,target_fraction=.99999999)
    sigma = 50/np.sqrt(2*np.log(2))
    # Integral of molar epsilon over wavenumber (cm^-1) per oscillator strength.
    oscillator_to_molar_area = constants.Avogadro*constants.e**2/(
        40*constants.epsilon_0*constants.m_e*constants.c**2*np.log(10))
    predicted = {name:np.zeros(len(data)) for name,(data,_) in external.items()}
    sticks = []
    for row in ti['lines']:
        energy, strength = row['wavenumber_cm'],row['weighted_strength_au2']
        if energy <= 0: continue
        oscillator = 2/3*energy/CM_PER_HARTREE*strength
        peak = oscillator_to_molar_area*oscillator/(sigma*np.sqrt(2*np.pi))
        for name,(data,_) in external.items():
            predicted[name] += peak*np.exp(-.5*((data[:,0]-energy)/sigma)**2)
        if row['initial_quanta']==[0,0,0] and row['final_quanta'] in ([0,0,0],[1,0,0],[0,1,0],[1,1,0]):
            sticks.append(dict(initial=row['initial_quanta'],final=row['final_quanta'],
                shift_cm=energy-model.origin_cm,FC_strength=row['strength_au2'],thermal_peak_molar=peak))
    errors = {}
    for name,(data,_) in external.items():
        axis = data[:,0]; native = predicted[name]
        errors[name] = dict(max_absolute_over_external_peak=float(max(abs(native-data[:,1]))/max(data[:,1])),
            integrated_absolute_over_external_area=float(np.trapz(abs(native-data[:,1]),axis)/np.trapz(data[:,1],axis)),
            native_to_external_area=float(np.trapz(native,axis)/np.trapz(data[:,1],axis)))
    out = ROOT/'matched-checkpoint-comparison-v1'; out.mkdir(exist_ok=True)
    np.savez_compressed(out/'profiles.npz',wavenumbers_cm=external['ti'][0][:,0],native=predicted['ti'],
        l718_ti=external['ti'][0][:,1],l718_td=external['td'][0][:,1],
        td_wavenumbers_cm=external['td'][0][:,0],native_on_td_grid=predicted['td'])
    result = dict(host=socket.getfqdn(),electronic_model='B3LYP/6-31+G(d)',
        model='Cartesian AH, FC unit transition moment',requested_temperature_K=0.,actual_temperature_K=temperature,
        temperature_note='Archived l718 executions report 298.15 K despite the requested zero; native comparison uses the actual reported temperature.',
        Gaussian_HWHM_cm=50.,origin_cm=model.origin_cm,mode_map=j.tolist(),shift_final=shift.tolist(),
        ground_FC=float(np.exp(2*harmonic_gaussian_generator(model)['log_ground'])),
        matched_sticks=sticks,diagnostics=ti['diagnostics'],profile_errors=errors,
        external_TI_TD_max_over_peak_on_interpolated_grid=float(max(abs(external['ti'][0][:,1]-np.interp(
            external['ti'][0][:,0],external['td'][0][:,0],external['td'][0][:,1])))/max(external['ti'][0][:,1])),
        normalization='Absolute molar epsilon from physical constants and unit dipole; no area, peak or energy fit',
        new_electronic_jobs=0,seconds=perf_counter()-tick,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [SOURCE/'h2o.fchk',SOURCE/'h2o_plus.fchk',ROOT/'water_fc_ti.log',ROOT/'water_fc_td.log']})
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4): main()
