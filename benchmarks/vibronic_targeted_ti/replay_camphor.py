"""Qualify the public targeted API by resuming the existing four-million lines."""
import argparse
import json
from pathlib import Path
import shutil
import socket
import time
import numpy as np
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,harmonic_gaussian_generator
from matrix_trinity.vibronic_targeted import SpectralSelectionTarget
from matrix_trinity.vibronic_optical import harmonic_circular_spectrum
from matrix_trinity.vibronic_workflow import vibronic_json_value


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('executable',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    z=np.load(a.root/'ecd/model.npz');td=np.load(a.root/'ecd/zero-FCHT.npz')
    model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['electric'],z['electric_gradient'])
    target=SpectralSelectionTarget([[30000.,33000.]],td['wavenumbers_cm'],td['densities'],
        td['densities'][:2].sum(axis=0),gaussian_sigma_cm=100.)
    predicted=target.automatic_bias(model,harmonic_gaussian_generator(model),0.,1.)
    out=a.output;out.mkdir(parents=True,exist_ok=True);checkpoint=out/'checkpoint'
    if not checkpoint.exists():shutil.copy2(a.root/'band-selection-20261102/bias0.001-balanced0/checkpoint',checkpoint)
    start=time.perf_counter()
    # Keep the established ordering so every completed recurrence is reused.
    result=harmonic_circular_spectrum(model,z['electric'],z['magnetic'],
        electric_gradient=z['electric_gradient'],magnetic_gradient=z['magnetic_gradient'],
        method='TI',selection='targeted',selection_windows_cm=[[30000.,33000.]],target_fraction=.99,
        selection_energy_bias_per_cm=None if predicted==.001 else .001,
        temperature_K=0.,gaussian_sigma_cm=100.,time_step_fs=.25,time_points=4097,
        maximum_transitions=4000000,maximum_states=4000000,maximum_integrals=16000000,
        checkpoint_path=checkpoint,resume=True,backend='cpp',native_executable=a.executable)
    d=result['diagnostics'];t=d['targeted_selection']
    report=dict(schema='sati.targeted_ti.camphor_replay.v1',host=socket.getfqdn(),
        wall_seconds=time.perf_counter()-start,automatic_bias_prediction=predicted,
        checkpoint_preserved=True,new_electronic_jobs=0,
        passed=bool(d['converged'] and d['checkpoint_resumed'] and d['evaluated_transitions']==4000000
            and np.all(t['bank_recovery_fraction']>=.99)),diagnostics=d)
    (out/'result.json').write_text(json.dumps(vibronic_json_value(report),indent=2)+'\n')
    print(json.dumps(vibronic_json_value(report),indent=2),flush=True)
    if not report['passed']:raise RuntimeError('General targeted camphor replay failed')


if __name__=='__main__':main()
