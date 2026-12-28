"""Compare absolute camphor band strengths and unshifted experimental g."""
import argparse
import json
import socket
from pathlib import Path
import numpy as np
from scipy.constants import fine_structure


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('evidence',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    root=a.evidence;s=json.loads((root/'summary.json').read_text())
    source=json.loads((root/'experimental-source.json').read_text());observation=source['band_observations']
    exp=np.loadtxt(root/'experimental-g.csv',delimiter=',',skiprows=1)
    wave=np.arange(np.ceil(min(exp[:,0])*4)/4,np.floor(max(exp[:,0])*4)/4+.01,.25)
    measured=np.interp(wave,exp[:,0],exp[:,1]);rows={}
    for approximation in ('FC','FCHT'):
        z=np.load(root/('room-'+approximation+'.npz'))
        # Compare 4R/D, as used by the source experiment, with the enantiomer
        # sign matched. No wavelength/energy shift or scale fit is performed.
        g=-4*z['densities'][2]/np.maximum(z['densities'][0],np.finfo(float).tiny)
        calculated=np.interp(1e7/wave,z['wavenumbers_cm'],g)
        rule=s['cases']['room-'+approximation]['sum_rules']
        D=rule[0];R=abs(rule[2])/fine_structure;band_g=4*abs(rule[2])/D
        rows[approximation]=dict(D_atomic=D,R_in_e2_a0_hbar_over_me=R,
            g_electric_dipole_denominator=band_g,
            D_relative_error=D/observation['D_atomic']-1,
            R_relative_error=R/observation['R_in_e2_a0_hbar_over_me']-1,
            g_relative_error=band_g/observation['g_electric_dipole_denominator']-1,
            g_profile_RMS_absolute=float(np.sqrt(np.mean((calculated-measured)**2))),
            g_max_wavelength_nm=float(wave[np.argmax(calculated)]))
    report=dict(schema='camphor.experimental.comparison.v1',
        profile_window_nm=[float(min(wave)),float(max(wave))],profile_grid_step_nm=.25,
        fitted_energy_shift_cm=0.,fitted_intensity_scale=None,
        source=source,experimental_g_max_wavelength_nm=float(exp[np.argmax(exp[:,1]),0]),
        cases=rows)
    (root/'experimental-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
