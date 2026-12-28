"""Numerical qualification of the completed camphor E1/M1 spectra on Oracle."""
import argparse
import json
import socket
from pathlib import Path
import numpy as np
from matrix_trinity.vibronic_harmonic import PHASE_PER_CM_FS


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    root=a.output; summary=json.loads((root/'summary.json').read_text())
    base=np.load(root/'room-FCHT.npz');fine=np.load(root/'room-fine-FCHT.npz')
    x=base['wavenumbers_cm']; mask=(x>25000)&(x<45000)
    controls={}
    for k,label in enumerate(('electric','magnetic','rotatory')):
        ref=np.interp(x,fine['wavenumbers_cm'],fine['densities'][k])
        controls[label+'_time_step_relative_peak_error']=float(np.max(abs(base['densities'][k,mask]-ref[mask]))/np.max(abs(ref[mask])))
    for name in ('zero-FC','zero-FCHT','room-FC','room-FCHT','room-fine-FC','room-fine-FCHT'):
        z=np.load(root/(name+'.npz')); xx=z['wavenumbers_cm'];yy=z['densities'];rule=z['sum_rules']
        # Full periodic FFT grid, without clipping signed ECD values.
        integrals=np.sum(yy,axis=1)*(xx[1]-xx[0])
        controls[name+'_integrated_rule_relative_error']=float(np.max(abs(integrals-rule)/np.maximum(abs(rule),1e-30)))
    ti=np.load(root/'TI-FCHT.npz');td=np.load(root/'zero-FCHT.npz')
    indices=np.linspace(0,400,41,dtype=int)
    times=td['times_fs'][indices]; actual=np.zeros((3,len(times)),complex)
    for start in range(0,len(ti['wavenumbers_cm']),4096):
        stop=start+4096
        actual+=ti['strengths'][:,start:stop]@np.exp(-1j*PHASE_PER_CM_FS*ti['wavenumbers_cm'][start:stop,None]*times[None,:])
    errors=np.max(abs(actual-td['correlations'][:,indices]),axis=1)
    diag=summary['TI']['diagnostics'];bounds=np.asarray(diag['observable_omission_bounds'])
    controls.update(ti_transitions=len(ti['wavenumbers_cm']),
        ti_diagnostics=diag,ti_td_correlation_max_error=errors.tolist(),
        ti_td_positive_norm_omission_bounds=bounds.tolist(),
        ti_td_within_omission_bounds=bool(np.all(errors<=bounds+1e-10)))
    # Reflection of an enantiomer changes the axial magnetic tensor sign
    # relative to a polar E1 tensor. This changes the signed interference only.
    controls['signed_spectrum_retained']=bool(np.min(base['densities'][2])<0)
    controls['dissymmetry_bound_violations']=summary['cases']['room-FCHT']['diagnostics']['dissymmetry_bound_violations']
    controls['passed']=bool(controls['ti_td_within_omission_bounds']
        and controls['electric_time_step_relative_peak_error']<1e-4
        and controls['rotatory_time_step_relative_peak_error']<1e-4
        and controls['dissymmetry_bound_violations']==0
        and max(v for k,v in controls.items() if k.endswith('_integrated_rule_relative_error'))<1e-7)
    (root/'qualification.json').write_text(json.dumps(controls,indent=2)+'\n')
    print(json.dumps(controls,indent=2))
    if not controls['passed']:raise RuntimeError('ECD qualification failed')


if __name__=='__main__':main()
