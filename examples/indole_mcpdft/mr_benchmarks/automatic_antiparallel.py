"""Target-free application of an occupation-based common-state coefficient.

This executable pilot uses an explicitly supplied calibration card and only
spin-natural occupations plus ensemble weights at application time. It does
not read excitation targets, thermochemical references or molecule-fit data.
Scientific transferability of the current calibration is not established.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from natural_static_measure import indices


def determine(states,calibration):
    assert calibration['descriptor']=='I_ND/(I_ND+I_D)'
    values=[];weights=[]
    for state in states:
        spectra=state['spin_natural_occupations'];assert len(spectra)==2
        diagnostic=indices([np.diag(np.asarray(s,dtype=float)) for s in spectra])
        weight=float(state['weight']);assert weight>=0
        values.append(dict(name=state['name'],q=diagnostic['static_fraction'],weight=weight))
        weights.append(weight)
    assert sum(weights)>0
    mean=sum(row['q']*row['weight'] for row in values)/sum(weights)
    low=float(calibration['b_at_q0']);high=float(calibration['b_at_q1'])
    assert 0<=low<=1 and 0<=high<=1
    b=(1-mean)*low+mean*high
    return dict(common_coefficient=True,ensemble_mean_q=mean,HF_exchange=.2,CAS_parallel=.2,CAS_antiparallel=b,
                on_top_exchange=.8,on_top_parallel=.8,on_top_antiparallel=1-b,states=values,
                calibration_status=calibration['status'],reference_energies_used_at_application=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('occupations',type=Path);p.add_argument('calibration',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    input_data=json.loads(args.occupations.read_text());calibration=json.loads(args.calibration.read_text())
    result=determine(input_data['states'],calibration)
    args.output.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
