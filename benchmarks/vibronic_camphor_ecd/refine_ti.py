"""Compare existing general TI selectors on the SAME camphor E1/M1 model."""
import argparse
import json
from pathlib import Path
import socket
import time
import numpy as np
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_optical import harmonic_circular_spectrum
from matrix_trinity.vibronic_workflow import vibronic_json_value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('--executable',type=Path,required=True)
    p.add_argument('--proposal',choices=['gaussian_c2','operator_c2'],required=True)
    p.add_argument('--transitions',type=int,default=500000)
    p.add_argument('--label',default='')
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    z=np.load(a.root/'ecd/model.npz')
    model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),
        z['electric'],z['electric_gradient'])
    out=a.root/'ti-refinement'/(a.label+a.proposal);out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    print('Starting',a.proposal,a.transitions,flush=True)
    result=harmonic_circular_spectrum(model,z['electric'],z['magnetic'],
        electric_gradient=z['electric_gradient'],magnetic_gradient=z['magnetic_gradient'],
        method='TI',selection='adaptive',selection_proposal=a.proposal,target_fraction=.99,
        temperature_K=0.,maximum_transitions=a.transitions,maximum_states=a.transitions,
        maximum_integrals=4*a.transitions,checkpoint_path=out/'checkpoint',
        resume=(out/'checkpoint').exists(),checkpoint_interval_seconds=15.,
        backend='cpp',native_executable=a.executable)
    elapsed=time.perf_counter()-start
    strengths=result['strengths'];norm=strengths[:2].sum(axis=0)
    report=dict(schema='sati.camphor.ti.selector.v1',proposal=a.proposal,
        transition_budget=a.transitions,wall_seconds=elapsed,
        sum_rules=result['sum_rules'],diagnostics=result['diagnostics'],
        captured_strengths=strengths.sum(axis=1),maximum_line_bank_norm=float(max(norm)),
        effective_line_count_within_selected=float(norm.sum()**2/(norm@norm)))
    (out/f'result-{a.transitions}.json').write_text(json.dumps(vibronic_json_value(report),indent=2)+'\n')
    np.savez_compressed(out/f'lines-{a.transitions}.npz',
        wavenumbers_cm=result['wavenumbers_cm'],strengths=strengths,
        initial_quanta=result['initial_quanta'],final_quanta=result['final_quanta'])
    print(json.dumps(vibronic_json_value(report),indent=2),flush=True)


if __name__=='__main__':main()
