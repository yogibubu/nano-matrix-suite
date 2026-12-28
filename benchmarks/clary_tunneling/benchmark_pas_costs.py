"""Matched two-step PAS versus full acquisition cost on the analytic H2CO PES.

Wall times are for this numerical-derivative PES backend, not DFT timings.
Electronic packet counts are portable; calibration references cost separately.
"""
import json
import numpy as np
from qualify_pas_h2co import (
    FieldProvider,
    FormaldehydeSurface,
    MASSES,
    REPORT,
    acquire,
    modes,
    saddle_definition,
    serial,
)


def run():
    pes=FormaldehydeSurface();previous=json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    xyz=np.array(previous['saddle']['xyz_A']);freq,vectors=modes(pes,xyz,MASSES);definition=saddle_definition(xyz)
    plan=json.loads((REPORT/'pas_irc_transverse_validation.json').read_text());output={}
    for kind in ['internal','cartesian']:
        p=plan['charts'][kind]['primary_modes'];a=plan['charts'][kind]['auxiliary_modes'];cases={}
        for label,primary,auxiliary in [('full',list(range(1,6)),[]),('PAS',p,a)]:
            runs=[]
            for repeat in range(3):
                provider=FieldProvider(pes,xyz,freq,vectors,kind,definition)
                measured=acquire(provider,np.zeros(6),primary,auxiliary)
                counts=measured['derivative_packets'];counts=dict(counts)
                counts['gradient_only']=counts['gradient']-counts['hessian']
                runs.append(dict(elapsed_s=measured['elapsed_s'],packets=counts))
            cases[label]=dict(runs=runs,median_s=float(np.median([r['elapsed_s'] for r in runs])))
        output[kind]=dict(primary_modes=p,auxiliary_modes=a,cases=cases,
            measured_PES_backend_speedup=cases['full']['median_s']/cases['PAS']['median_s'],
            nominal_single_step=dict(full_hessians=13,PAS_hessians=3+2*len(p),PAS_gradients=2*len(a),mixed_corner_energies=4*len(a)*(len(a)-1)//2))
        print(kind,output[kind]['measured_PES_backend_speedup'],flush=True)
    result=dict(machine='local laptop',repetitions=3,scope='matched two-step derivative packets; numerical PES backend timings, not electronic structure wall times',charts=output)
    (REPORT/'pas_acquisition_costs.json').write_text(json.dumps(serial(result),indent=2)+'\n')
    return result

if __name__=='__main__':run()
