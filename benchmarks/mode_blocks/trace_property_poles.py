"""Read-only diagnostic of the first large virtual second-order coefficient."""
import argparse
import importlib.util
from pathlib import Path
import socket
import sys
import json
import numpy as np
from threadpoolctl import threadpool_limits
from prepare_cascade_case import load_field
from requalify_cascade import result_from_reference,atomic
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
import matrix_trinity.native_resonant_property as original


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('case','model','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--pairs',type=int,nargs='+',required=True)
    p.add_argument('--coefficient',type=float,default=.3)
    p.add_argument('--compute-host',required=True)
    a=p.parse_args();assert socket.gethostname()==a.compute_host=='oracle.sns.it'
    if len(a.pairs)%2:raise ValueError('Endpoint pairs required')
    a.output.mkdir(parents=True,exist_ok=True)
    source=Path(original.__file__).read_text()
    needle='    return _remember(slot, kind, n, shift, value/denominator, memo)'
    replacement=(f"    if kind == 10 and abs(value/denominator)>{a.coefficient!r}:\n"
                 "        raise ValueError('diagnostic coefficient', kind, denominator, n.copy(), shift.copy(), value)\n"+needle)
    assert source.count(needle)==1
    path=a.output/'instrumented_native.py';path.write_text(source.replace(needle,replacement))
    name='matrix_trinity._virtual_coefficient_diagnostic'
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module)
    ref=np.load(a.model/'reference.npz');states=ref['states'];field=load_field(a.case)
    with np.load(a.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    prop=SonicPropertyDerivatives(np.r_[d1,d1],np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    provider=module.NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,prop,
        modalized=_modalize_sonic_field(field),maximum_work=1000000000,moment_cache_bytes=0)
    records=[]
    for i,j in np.array(a.pairs).reshape(-1,2):
        try:
            value=provider.moments(states[[i]],states[[j]])
            record=dict(pair=[int(i),int(j)],orders=value.real.tolist())
        except ValueError as error:
            if error.args[0]!='diagnostic coefficient':raise
            _,kind,gap,n,shift,_exception_value=error.args
            # Re-evaluate with the uninstrumented scalar operator: complex
            # exception payloads are not reliable numerical return values.
            counter=np.zeros(1,np.int64);memo=provider._field_cache()
            terms=[original._field_value(k,n,shift,provider.data,counter,1000000000,memo) for k in (1,8,9)]
            numerator=terms[0]+terms[1]-terms[2]
            if abs(numerator/gap)<=a.coefficient:
                raise ValueError('Instrumented trigger not reproduced independently')
            endpoints=(n,n+shift)
            record=dict(pair=[int(i),int(j)],kind=int(kind),gap_cm=float(gap),coefficient=float(abs(numerator/gap)),
                numerator_cm=[float(numerator.real),float(numerator.imag)],
                occupations=[row.tolist() for row in endpoints],
                catalog_indices=[np.flatnonzero(np.all(states==row,axis=1)).tolist() for row in endpoints])
        records.append(record);atomic(a.output/'diagnosis.json',dict(records=records,production_unchanged=True))
        print(json.dumps(record),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
