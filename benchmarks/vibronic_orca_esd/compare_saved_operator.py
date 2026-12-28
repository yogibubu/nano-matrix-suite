"""Qualify FC, HT and total spectra against completed phase-resolved ESD data."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import re
import numpy as np
from matrix_orca.esd import read_esd_harmonic_data
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_native import write_native_operator_input, execute_prepared_native_harmonic


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fields',nargs=2,type=Path,required=True)
    p.add_argument('--external-log',type=Path,required=True)
    p.add_argument('--external-spectrum',type=Path,required=True)
    p.add_argument('--external-input',type=Path,help='Original ORCA input with explicit full-precision DELE')
    p.add_argument('--executable',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--expected-host',required=True)
    a=p.parse_args()
    if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
    a.output.mkdir(parents=True,exist_ok=True)
    gap=None
    if a.external_input:
        match=re.search(r'^\s*DELE\s+([-+0-9.eEdD]+)',a.external_input.read_text(),re.MULTILINE|re.IGNORECASE)
        if not match:raise ValueError('Explicit original DELE required')
        gap=float(match[1].replace('D','E').replace('d','e'))
    d=read_esd_harmonic_data(*a.fields,a.external_log,electronic_gap_cm=gap)
    text=a.external_log.read_text();summary=text[text.rindex('***Everything is set'):]
    temperature=float(re.search(r'Temperature used:\s*([-+0-9.eE]+)',summary)[1])
    if not np.isfinite(temperature) or temperature<0:raise ValueError('Finite nonnegative temperature required')
    external=np.loadtxt(a.external_spectrum,skiprows=1)
    if external.shape[1]!=4:raise ValueError('ESD total/FC/HT profile columns required')
    wi,wf=d.initial_frequencies_cm,d.final_frequencies_cm
    qmap=np.sqrt(wf)[:,None]*d.mode_map/np.sqrt(wi)[None,:]
    h=d.final_gradient_dimensionless_au;constant=h@d.final_shift_dimensionless
    model=HarmonicVibronicModel(wi,wf,d.mode_map,d.final_shift_dimensionless,
        d.electronic_gap_cm,d.reference_dipole_au+constant,h@qmap)
    constants=np.r_[d.reference_dipole_au,constant]
    gradients=np.vstack([np.zeros((3,len(wi))),h@qmap])
    forms=np.zeros((3,6,6))
    for j in range(3):
        forms[0,j,j]=1
        forms[2,j,j]=forms[2,j+3,j+3]=forms[2,j,j+3]=forms[2,j+3,j]=1
    forms[1]=forms[2]-forms[0]
    path=a.output/'native.dat'
    write_native_operator_input(model,path,constants,forms,gradients=gradients,method='TD',
        temperature_K=temperature,time_step_fs=d.input_time_step_fs,
        time_points=d.time_points,gaussian_sigma_cm=d.gaussian_sigma_cm,fft_padding_factor=8,
        lower_cm=float(external[0,0]),upper_cm=float(external[-1,0]),grain_cm=1.)
    result=execute_prepared_native_harmonic(path,a.output/'native',executable=a.executable)
    native=np.loadtxt(result['artifacts']['spectrum'],skiprows=1)
    prefactor=float(path.read_text().splitlines()[2].split()[-1]);x=external[:,0]
    report=dict(host=socket.getfqdn(),operator='FC+HT',modes=len(wi),
        grid=dict(temperature_K=temperature,time_step_fs=d.input_time_step_fs,time_points=d.time_points,
            gaussian_sigma_cm=d.gaussian_sigma_cm,lorentz_hwhm_cm=0.),
        source_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (*a.fields,a.external_log,a.external_spectrum)},
        derivative_units='Stored atomic mass-weighted derivatives divided by sqrt(omega_au)',
        electronic_gap_cm=d.electronic_gap_cm,gap_source='original DELE' if a.external_input else 'rounded output summary',
        intensity_fitted=False,energy_fitted=False,new_electronic_jobs=0,
        scope='Unmodified external spectra and a separately labelled analytic zero-endpoint audit',
        native_result=result,cases={})
    if a.external_input:
        report['source_hashes'][str(a.external_input)]=hashlib.sha256(a.external_input.read_bytes()).hexdigest()
    columns=[x]
    for index,(name,esd_column) in enumerate((('FC',2),('HT_including_interference',3),('total',1))):
        y=np.interp(x,native[:,0],native[:,index+1])*prefactor*x
        raw=external[:,esd_column]
        endpoint=prefactor*x*result['sum_rules'][index]*2.99792458e-5*d.input_time_step_fs
        audited=raw-endpoint
        report['cases'][name]=dict(sum_rule=result['sum_rules'][index],
            raw_maximum_difference_relative_native_peak=float(np.max(abs(raw-y))/y.max()),
            audited_maximum_difference_relative_native_peak=float(np.max(abs(audited-y))/y.max()),
            audited_integrated_ratio=float(np.trapezoid(audited,x)/np.trapezoid(y,x)),
            maximum_native_cm=float(x[np.argmax(y)]),maximum_external_cm=float(x[np.argmax(raw)]))
        columns.extend([raw,y,audited])
    np.savetxt(a.output/'comparison.tsv',np.array(columns).T,
        header='energy_cm FC_ESD FC_native FC_endpoint_audit HT_ESD HT_native HT_endpoint_audit total_ESD total_native total_endpoint_audit')
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
