"""Check exact packet reuse against completed molecular UV checkpoints."""
from pathlib import Path
import argparse,hashlib,json,platform,time
import numpy as np
from threadpoolctl import threadpool_limits
from compare_uv_conditional_polyads import setup,calculate,read_continuation,SonicPropertyDerivatives
from uv_packet_workspace import UVPacketWorkspace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','diagonal','continuation','reference','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compute-host',required=True);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    a.output.mkdir(parents=True,exist_ok=True);field,prop,result=setup(a.inputs)
    joint=SonicPropertyDerivatives(np.concatenate((prop.first,prop.first)),np.concatenate((prop.second,np.zeros_like(prop.second))),np.concatenate((prop.third,np.zeros_like(prop.third))))
    with np.load(a.diagonal) as z:L=z['linear_cm'];X=z['quadratic_cm']
    cont=read_continuation(a.continuation,L,X);workspace=UVPacketWorkspace(field,joint);cases=[]
    for E in (42000,53000):
        folder=a.reference/f'E{E}'
        with np.load(folder/'profiles.npz') as z:largest=int(z['sample_histograms'][:,0].sum(1).argmax())
        for i in dict.fromkeys((largest,0,31)):cases.append(folder/f'packet_{i:04d}.npz')
    records=[]
    for k,path in enumerate(cases):
        with np.load(path) as z:n=z['background'];expected_g=z['gaps_cm'];expected_p=z['power_relative']
        start=time.perf_counter();g,power,_=calculate(field,prop,result,L,X,n,3,cont,workspace);seconds=time.perf_counter()-start
        np.testing.assert_allclose(g,expected_g,rtol=1e-12,atol=2e-9)
        np.testing.assert_allclose(power,expected_p,rtol=2e-9,atol=1e-5)
        row=dict(reference=str(path),seconds=seconds,maximum_gap_error_cm=float(abs(g-expected_g).max()),
            maximum_power_error_relative_to_largest_power=float(abs(power-expected_p).max()/abs(expected_p).max()))
        if k==1:
            t=time.perf_counter();gg,pp,_=calculate(field,prop,result,L,X,n,3,cont);row['fresh_factory_warm_seconds']=time.perf_counter()-t
            np.testing.assert_allclose(g,gg,rtol=1e-12,atol=2e-9);np.testing.assert_allclose(power,pp,rtol=2e-9,atol=1e-5)
            row['speedup_against_warm_fresh_factory']=row['fresh_factory_warm_seconds']/seconds
        records.append(row);print(row,flush=True)
    report=dict(host=platform.node(),records=records,qualified=True,
        source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (Path(__file__),Path(__file__).with_name('uv_packet_workspace.py'),Path(__file__).with_name('compare_uv_conditional_polyads.py'),a.continuation)},
        scope='Complete complex-order contractions and root powers on original hot backgrounds; unchanged field, metric, resonance masks and continuation. No physical simplification.')
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
