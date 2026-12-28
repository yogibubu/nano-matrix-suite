"""Verify exact outputs, finite-temperature behavior and cold-path timing."""
import argparse
import importlib.util
import json
from pathlib import Path
import socket
import numpy as np
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_native_kernels import NativeKernels
from matrix_trinity.vibronic_operator_adaptive import adaptive_operator_ti


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','reference_module','executable'):p.add_argument(name,type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    spec=importlib.util.spec_from_file_location('matrix_trinity.operator_reference',a.reference_module)
    reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
    tree=a.root/'ti-refinement'
    before=json.loads((tree/'operator_c2/result-500000.json').read_text())
    after=json.loads((tree/'cold-sort-free-operator_c2/result-500000.json').read_text())
    x=np.load(tree/'operator_c2/lines-500000.npz');y=np.load(tree/'cold-sort-free-operator_c2/lines-500000.npz')
    report=dict(cold_bitwise_identical=all(np.array_equal(x[k],y[k]) for k in x.files),
        cold_reference_seconds=before['wall_seconds'],cold_new_seconds=after['wall_seconds'],
        cold_speedup=before['wall_seconds']/after['wall_seconds'],
        cold_timing_seconds=after['diagnostics']['timing_seconds'])
    model=HarmonicVibronicModel(np.array([125.,730.,1420.]),np.array([133.,760.,1380.]),
        np.array([[.98,-.16,.0],[.16,.98,.02],[0.,-.02,1.]]),np.array([.4,-.3,.2]),
        30000.,np.array([.1,.2,.3]),np.eye(3)*.01)
    c=np.array([.1,.2,.3,.001j,.002j,.003j]);h=np.zeros((6,3),complex);h[:3]=.01*np.eye(3);h[3:]=.001j*np.eye(3)
    forms=np.zeros((3,6,6),complex);forms[0,:3,:3]=np.eye(3);forms[1,3:,3:]=np.eye(3)
    forms[2,:3,3:]=-.5j*np.eye(3);forms[2,3:,:3]=.5j*np.eye(3)
    lib=NativeKernels(str(a.executable)+'.kernels.so')
    g,constant,linear,rules,norm,q=lib.prepare_bank(model,c,h,forms,298.15)
    common=dict(schema='matrix.sati.operator_spectrum.v1',method='TI',kind='absorption',
        origin_cm=model.origin_cm,sum_rules=rules,bank_norm_sum_rule=norm)
    controls=dict(temperature_K=298.15,maximum_initial_quanta=2,maximum_final_quanta=4,
        maximum_class=3,maximum_states=2000,maximum_transitions=2000,maximum_integrals=100000,
        workers=1,target_fraction=.99,selection_batch_size=128,selection_maximum_per_mode_quanta=8,
        native_library=lib)
    outputs=[f(model,1.,c,h,forms,g,constant,linear,common,**controls)
        for f in (reference.adaptive_operator_ti,adaptive_operator_ti)]
    report['thermal_bitwise_identical']=all(np.array_equal(outputs[0][k],outputs[1][k])
        for k in ('wavenumbers_cm','strengths','initial_quanta','final_quanta'))
    report['thermal_population_identical']=outputs[0]['diagnostics']['initial_population_retained']==outputs[1]['diagnostics']['initial_population_retained']
    report['passed']=report['cold_bitwise_identical'] and report['thermal_bitwise_identical'] and report['thermal_population_identical']
    (tree/'operator-optimization-qualification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if not report['passed']:raise RuntimeError('Operator optimization changed numerical results')


if __name__=='__main__':main()
