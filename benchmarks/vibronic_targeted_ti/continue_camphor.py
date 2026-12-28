"""Resume the 75-mode checkpoint until area AND all TD profiles agree."""
import argparse
import json
from pathlib import Path
import shutil
import socket
import time
import numpy as np
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_optical import harmonic_circular_spectrum
from matrix_trinity.vibronic_workflow import vibronic_json_value


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('executable',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    z=np.load(a.root/'ecd/model.npz')
    model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['electric'],z['electric_gradient'])
    out=a.output;out.mkdir(parents=True,exist_ok=True);checkpoint=out/'checkpoint'
    source=a.root/'band-selection-20261102/bias0.001-balanced0/checkpoint'
    if not checkpoint.exists():shutil.copy2(source,checkpoint)
    with np.load(checkpoint) as archive:
        before=len(archive['payload_norms']);metadata=json.loads(str(archive['metadata']))
    start=time.perf_counter()
    result=harmonic_circular_spectrum(model,z['electric'],z['magnetic'],
        electric_gradient=z['electric_gradient'],magnetic_gradient=z['magnetic_gradient'],
        method='TI',selection='targeted',selection_windows_cm=[[30000.,33000.]],target_fraction=.99,
        selection_energy_bias_per_cm=.001,temperature_K=0.,gaussian_sigma_cm=100.,time_step_fs=.25,time_points=4097,
        maximum_transitions=6000000,maximum_states=6000000,maximum_integrals=24000000,
        selection_profile_peak_tolerance=.02,selection_profile_L1_tolerance=.01,
        selection_assignment_limit=20,selection_assignment_report_path=out/'assignments.json',
        checkpoint_path=checkpoint,resume=True,backend='cpp',native_executable=a.executable)
    d=result['diagnostics'];t=d['targeted_selection']
    report=dict(schema='sati.targeted_ti.camphor_profile_control.v1',host=socket.getfqdn(),
        wall_seconds=time.perf_counter()-start,previous_transitions=before,
        new_transition_evaluations=d['evaluated_transitions']-before,
        new_integrals=d['cached_integrals']-metadata['cache_count'],
        new_electronic_jobs=0,checkpoint_preserved=True,
        passed=bool(d['converged'] and np.all(t['bank_recovery_fraction']>=.99) and np.all(t['profile_criteria_met'])),
        diagnostics=d,assignment_report_path=str(out/'assignments.json'))
    (out/'result.json').write_text(json.dumps(vibronic_json_value(report),indent=2)+'\n')
    print(json.dumps(vibronic_json_value(report),indent=2),flush=True)
    if not report['passed']:raise RuntimeError('Camphor profile goal remains unconverged')


if __name__=='__main__':main()
