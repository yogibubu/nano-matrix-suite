"""Qualify general energy/operator ranking without changing physical strengths."""
import argparse
import importlib.util
import json
from pathlib import Path
import socket
import tempfile
import numpy as np
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_native_kernels import NativeKernels
from matrix_trinity.vibronic_operator_adaptive import adaptive_operator_ti


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('executable',type=Path);p.add_argument('reference_module',type=Path)
    p.add_argument('output',type=Path);a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    spec=importlib.util.spec_from_file_location('matrix_trinity.operator_reference',a.reference_module)
    reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
    angle=.23;j=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    model=HarmonicVibronicModel(np.array([240.,810.]),np.array([270.,760.]),j,
        np.array([.4,-.3]),30000.,np.array([.1,.2,.3]),np.zeros((3,2)))
    c=np.array([.1,.2,.001j]);h=np.array([[.01,.02],[.02,-.01],[.001j,.002j]])
    forms=np.array([np.eye(3),[[1,0,0],[0,0,0],[0,0,0]],[[0,0,-.5j],[0,0,0],[.5j,0,0]]])
    lib=NativeKernels(str(a.executable)+'.kernels.so');report={}
    for temperature in [0.,298.15]:
        g,constant,linear,rules,norm,q=lib.prepare_bank(model,c,h,forms,temperature)
        common=dict(sum_rules=rules,bank_norm_sum_rule=norm)
        controls=dict(temperature_K=temperature,maximum_initial_quanta=2,maximum_final_quanta=4,
            maximum_class=2,maximum_states=10000,maximum_transitions=10000,maximum_integrals=100000,
            workers=1,target_fraction=1.,selection_batch_size=128,selection_maximum_per_mode_quanta=4,
            native_library=lib,selection_proposal='operator_c2')
        def run(fn,**extra):return fn(model,1.,c,h,forms,g,constant,linear,common,**(controls|extra))
        base=run(reference.adaptive_operator_ti);default=run(adaptive_operator_ti)
        report[str(temperature)+'_default_bitwise']=all(np.array_equal(base[k],default[k]) for k in
            ['wavenumbers_cm','strengths','initial_quanta','final_quanta'])
        def ordered(result):
            states=np.column_stack([result['initial_quanta'],result['final_quanta']])
            order=np.lexsort(states.T[::-1]);return states[order],result['strengths'][:,order]
        x,s=ordered(base)
        for bias,weights in [(3e-4,None),(0.,[1.,2.,100.]),(3e-4,[1.,2.,100.])]:
            result=run(adaptive_operator_ti,selection_energy_bias_per_cm=bias,selection_channel_weights=weights)
            y,t=ordered(result)
            passed=np.array_equal(x,y) and np.allclose(s,t,rtol=3e-13,atol=3e-18)
            report[f'{temperature}_bias{bias}_weights{weights}']=bool(passed)
        python_result=run(adaptive_operator_ti,native_library=None,
            selection_energy_bias_per_cm=3e-4,selection_channel_weights=[1.,2.,100.])
        y,t=ordered(python_result)
        report[str(temperature)+'_python_cpp_agree']=bool(np.array_equal(x,y) and np.allclose(s,t,rtol=3e-13,atol=3e-18))
        try:run(adaptive_operator_ti,selection_energy_bias_per_cm=-10.)
        except ValueError:report[str(temperature)+'_unsafe_bias_rejected']=True
        else:report[str(temperature)+'_unsafe_bias_rejected']=False
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'checkpoint'
            run(adaptive_operator_ti,checkpoint_path=path,maximum_states=30,maximum_transitions=30,
                selection_energy_bias_per_cm=3e-4)
            resumed=run(adaptive_operator_ti,checkpoint_path=path,resume=True,selection_energy_bias_per_cm=3e-4)
            y,t=ordered(resumed)
            report[str(temperature)+'_resume_exact']=bool(np.array_equal(x,y) and np.allclose(s,t,rtol=3e-13,atol=3e-18))
            try:run(adaptive_operator_ti,checkpoint_path=path,resume=True,selection_energy_bias_per_cm=4e-4)
            except ValueError:report[str(temperature)+'_changed_bias_rejected']=True
            else:report[str(temperature)+'_changed_bias_rejected']=False
    report['passed']=all(report.values());a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if not report['passed']:raise RuntimeError('Ranking qualification failed')


if __name__=='__main__':main()
