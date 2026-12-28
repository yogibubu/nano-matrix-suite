"""Exercise public targeted FC/HT, signed operator, ECD/CPL and restart APIs."""
import argparse
import json
from pathlib import Path
import socket
import tempfile
import numpy as np
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,orient_harmonic_model
from matrix_trinity.vibronic_ti import harmonic_vibronic_ti
from matrix_trinity.vibronic_observables import harmonic_operator_spectrum
from matrix_trinity.vibronic_optical import harmonic_circular_spectrum
from matrix_trinity.vibronic_workflow import vibronic_json_value


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('executable',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    angle=.23;j=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    model=HarmonicVibronicModel(np.array([240.,810.]),np.array([270.,760.]),j,
        np.array([.4,-.3]),30000.,np.array([.1,.2,.3]),np.array([[.01,.02],[.02,-.01],[.01,.01]]))
    controls=dict(backend='cpp',native_executable=a.executable,maximum_states=10000,maximum_transitions=10000,
        maximum_integrals=100000,maximum_initial_quanta=4,maximum_final_quanta=8,
        selection_maximum_per_mode_quanta=8,selection_batch_size=16,workers=1)
    report={}
    for kind in ['absorption','emission']:
        oriented,direction=orient_harmonic_model(model,kind);origin=direction*oriented.origin_cm
        windows=([[origin-100,origin+400],[origin+500,origin+1600]] if kind=='absorption'
            else [[origin-1600,origin-500],[origin-400,origin+100]])
        for temperature in [0.,298.15]:
            for operator in ['FC','HT','FCHT']:
                result=harmonic_vibronic_ti(model,kind=kind,operator=operator,temperature_K=temperature,
                    selection='targeted',selection_windows_cm=windows,target_fraction=.90,line_format='columns',
                    selection_reference_controls=dict(gaussian_sigma_cm=75.,time_step_fs=.25,time_points=4097),**controls)
                d=result['diagnostics'];t=d['targeted_selection'];ratios=t['bank_recovery_fraction']
                key=f'{kind}-{temperature}-{operator}'
                report[key]=dict(passed=bool(d['converged'] and np.all(ratios>=.90)),
                    recovery=ratios,global_fraction=d['captured_fraction'],lines=d['evaluated_transitions'],
                    bias=d['selection_energy_bias_per_cm'])
    electric=model.transition_dipole_au;magnetic=1j*np.array([.001,.002,.003])
    optical_controls=controls|dict(gaussian_sigma_cm=75.,time_step_fs=.25,time_points=4097)
    windows=[[model.origin_cm-100,model.origin_cm+1600]]
    for backend in ['python','cpp']:
        result=harmonic_circular_spectrum(model,electric,magnetic,electric_gradient=model.transition_gradient_dimensionless_au,
            magnetic_gradient=1j*.001*np.ones((3,2)),selection='targeted',selection_windows_cm=windows,
            target_fraction=.90,**(optical_controls|dict(backend=backend)))
        d=result['diagnostics'];t=d['targeted_selection']
        report['ECD-'+backend]=dict(passed=bool(d['converged'] and np.all(t['bank_recovery_fraction']>=.90)
            and not t['physical_strengths_reweighted'] and not t['signed_strengths_clipped']),lines=d['evaluated_transitions'])
    oriented,direction=orient_harmonic_model(model,'emission');origin=direction*oriented.origin_cm
    cpl=harmonic_circular_spectrum(model,electric,magnetic,spectroscopy='CPL',selection='targeted',
        selection_windows_cm=[[origin-1600,origin+100]],target_fraction=.90,**optical_controls)
    report['CPL']=dict(passed=bool(cpl['diagnostics']['converged'] and cpl['spectroscopy']=='CPL'))
    lorentz=harmonic_operator_spectrum(model,electric,[np.eye(3)],selection='targeted',
        selection_windows_cm=windows,target_fraction=.90,
        **(optical_controls|dict(gaussian_sigma_cm=0.,lorentz_hwhm_cm=75.)))
    report['Lorentz']=dict(passed=bool(lorentz['diagnostics']['converged']))
    # A signed observable alone must still use the positive identity-bank TD
    # reference. Its integral can cancel and never defines completeness.
    c=np.array([.1,.01j]);h=np.array([[.01,.02],[.001j,.002j]])
    form=np.array([[[0,-.5j],[.5j,0]]])
    result=harmonic_operator_spectrum(model,c,form,gradients=h,selection='targeted',
        selection_windows_cm=windows,target_fraction=.90,**optical_controls)
    report['signed-only']=dict(passed=bool(result['diagnostics']['converged']
        and result['diagnostics']['targeted_selection']['reference_bank_areas'][0]>0))
    with tempfile.TemporaryDirectory() as directory:
        checkpoint=Path(directory)/'checkpoint'
        base=dict(selection='targeted',selection_windows_cm=windows,target_fraction=1.,selection_energy_bias_per_cm=0.)
        harmonic_circular_spectrum(model,electric,magnetic,checkpoint_path=checkpoint,
            **(optical_controls|dict(maximum_states=1,maximum_transitions=1)),**base)
        resumed=harmonic_circular_spectrum(model,electric,magnetic,checkpoint_path=checkpoint,resume=True,**optical_controls,**base)
        direct=harmonic_circular_spectrum(model,electric,magnetic,**optical_controls,**base)
        # Batch boundaries can change the number of lines at threshold crossing.
        # The physical traversal prefix and each of its strengths must agree.
        count=min(len(resumed['wavenumbers_cm']),len(direct['wavenumbers_cm']))
        report['restart']=dict(passed=bool(resumed['diagnostics']['checkpoint_resumed']
            and all(np.array_equal(resumed[k][:count],direct[k][:count]) for k in ['initial_quanta','final_quanta','wavenumbers_cm'])
            and np.allclose(resumed['strengths'][:,:count],direct['strengths'][:,:count],rtol=3e-13,atol=3e-18)),
            compared_prefix_lines=count,resumed_lines=len(resumed['wavenumbers_cm']),direct_lines=len(direct['wavenumbers_cm']))
        moved=harmonic_circular_spectrum(model,electric,magnetic,checkpoint_path=checkpoint,resume=True,
            **optical_controls,**(base|dict(selection_windows_cm=[[model.origin_cm,model.origin_cm+1200]])))
        report['changed-window-reuses-physical-checkpoint']=dict(passed=bool(moved['diagnostics']['checkpoint_resumed']))
    rejected=[]
    for bad in [[],[[3,2]],[[1,5],[4,6]],[[model.origin_cm,model.origin_cm+1]]]:
        try:harmonic_operator_spectrum(model,c,form,gradients=h,selection='targeted',selection_windows_cm=bad,**optical_controls)
        except ValueError:rejected.append(True)
        else:rejected.append(False)
    report['invalid-windows']=dict(passed=all(rejected))
    report['passed']=all(v['passed'] for v in report.values())
    a.output.write_text(json.dumps(vibronic_json_value(report),indent=2)+'\n');print(json.dumps(vibronic_json_value(report),indent=2),flush=True)
    if not report['passed']:raise RuntimeError('General targeted TI qualification failed')


if __name__=='__main__':main()
