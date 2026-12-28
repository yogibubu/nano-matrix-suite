"""Reuse a complete prepared dipole model as a general thermal operator bank."""
import argparse,hashlib,json,socket
from pathlib import Path
import numpy as np
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_native import write_native_operator_input


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--temperature',type=float,required=True);p.add_argument('--expected-host',required=True);a=p.parse_args()
    if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
    lines=a.input.read_text().splitlines()
    if len(lines)!=12 or lines[:2]!=['MATRIX_HARMONIC_EXECUTOR_V1','TD FCHT']:raise ValueError('Complete standalone physical TD/FCHT model required')
    header=np.array(lines[2].split(),float);n=int(header[0]);time=np.array(lines[4].split(),float)
    arrays=[np.array(row.split(),float) for row in lines[5:]]
    def complex_array(raw):return raw[::2]+1j*raw[1::2]
    wi,wf,J,shift,mu,h,mom=arrays
    model=HarmonicVibronicModel(wi,wf,J.reshape(n,n),shift,float(header[2]),complex_array(mu),complex_array(h).reshape(3,n),transition_momentum_dimensionless_au=complex_array(mom).reshape(3,n))
    a.output.parent.mkdir(exist_ok=True,parents=True)
    write_native_operator_input(model,a.output,model.transition_dipole_au,[np.eye(3)],gradients=model.transition_gradient_dimensionless_au,
        momenta=model.transition_momentum_dimensionless_au,method='TD',temperature_K=a.temperature,
        gaussian_sigma_cm=float(header[3]),lower_cm=float(header[4]),upper_cm=float(header[5]),grain_cm=float(header[6]),
        time_step_fs=float(time[0]),time_points=int(time[1]),fft_padding_factor=int(time[2]))
    a.output.with_suffix('.provenance.json').write_text(json.dumps(dict(source=str(a.input),source_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),
        target_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),temperature_K=a.temperature,modes=n,new_electronic_jobs=0),indent=2)+'\n')


if __name__=='__main__':main()
