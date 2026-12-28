"""Bounded equal-input/equal-thread TUMME 2023 solution timing on Mac Studio.

Reference receives its collision kernel already assembled (not timed), which
favours the reference. Our timing includes matrix-free collision construction.
All runs solve for the slow chemical decay, not merely one matrix action.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import contextlib
import hashlib
import io
import json
import platform
import subprocess
import sys
import time


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip() != 'Mac Studio di Vincenzo':
        raise SystemExit('verified Mac Studio required')
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'packages/matrix-kinetics/src'))
    reference=root/'reference/TUMME2023/src'
    sys.path.insert(0,str(reference))
    import numpy as np
    from threadpoolctl import threadpool_limits, threadpool_info
    import me_lib
    from matrix_kinetics.master_equation import (StateMeasure,ExponentialDownOperator,
        MasterEquationBuilder,BathCoupledEquation,equilibrium_population)
    rows=[]
    def error(message):
        raise RuntimeError(message)
    with threadpool_limits(limits=1):
        pools=threadpool_info()
        for wells, n in [(1,n) for n in (128,256,512,1024,2048)]+[(2,n) for n in (64,128,256,512,1024)]:
            width=3000/n
            state=StateMeasure('A',(np.arange(n)+.5)*width,np.full(n,width),
                2*np.log1p(np.arange(n)/n*20),'common',('SAM','rotation'))
            pi=equilibrium_population([state],300)
            sink=.01+.02*np.arange(n)/n
            states=[state]
            builder=MasterEquationBuilder(states,300)
            if wells==2:
                from matrix_kinetics.master_equation.states import C_CM_S
                other=StateMeasure('B',state.energy_cm,state.width_cm,state.log_counts+np.log(2),
                    state.reference,state.sectors)
                states.append(other)
                builder=MasterEquationBuilder(states,300)
                builder.add_isomerization('A','B',np.arange(n),np.arange(n),
                    .03*np.exp(state.log_counts)/(width*C_CM_S))
                builder.add_sink('B','products',sink*1.5)
            chemical=builder.add_sink('A','products',sink).build()
            pi=equilibrium_population(states,300)
            bath=ExponentialDownOperator(state,300,200,1000.)
            # Stream one basis column at a time; no timed reference construction.
            start=time.perf_counter()
            collision=np.empty((n,n))
            for i in range(n):
                v=np.zeros(n);v[i]=1;collision[:,i]=bath@v
            kernel_setup=time.perf_counter()-start
            well=NS(size=n,collid=NS(Z=1000.),kernel=np.eye(n)+collision/1000,
                sqrt_bolztmann=np.sqrt(pi[:n]),Q_real=float(pi[:n].sum()),Q_static=float(pi[:n].sum()))
            gvr=NS(well_stack=[well],bim_stack=[NS(Q_real=1.)],
                rxn_map=[[None,NS(kE=sink)],[NS(dk=pi[:n]*sink),None]],
                cycle_param=NS(T=300.,p=1.,ener_step=width,ener_ref=0.),
                precision='double',printkernelname=None,merge_threshold=1.)
            if wells==2:
                second=NS(size=n,collid=NS(Z=1000.),kernel=well.kernel.copy(),
                    sqrt_bolztmann=np.sqrt(pi[n:]),Q_real=float(pi[n:].sum()),Q_static=float(pi[n:].sum()))
                gvr.well_stack.append(second)
                forward=np.array([chemical.generator[i+n,i] for i in range(n)])
                reverse=np.array([chemical.generator[i,i+n] for i in range(n)])
                gvr.rxn_map=[[None,NS(kE=forward),NS(kE=sink)],
                    [NS(kE=reverse),None,NS(kE=sink*1.5)],
                    [NS(dk=pi[:n]*sink),NS(dk=pi[n:]*sink*1.5),None]]
            else:
                gvr.rxn_map[1][0].dk=pi*sink
            timings={'ours':[],'tumme':[]};last={};rates={}
            for repetition in range(4):
                # Alternate order to reduce warm-up/thermal bias; discard first.
                for owner in (('ours','tumme') if repetition%2==0 else ('tumme','ours')):
                    start=time.perf_counter()
                    if owner=='ours':
                        model=BathCoupledEquation(chemical,[(s.well,ExponentialDownOperator(s,300,200,1000.)) for s in states])
                        result=model.chemical_modes()
                        if not result.valid:
                            raise RuntimeError(result.reason)
                        last[owner]=(-result.eigenvalues_s1[:wells]).tolist()
                        rates[owner]=result.rates_s1
                    else:
                        result=me_lib.MasterEquation()
                        with contextlib.redirect_stdout(io.StringIO()):
                            result.solveRateConstant(gvr,NS(error=error))
                        last[owner]=result.L[:wells].tolist()
                        rates[owner]=result.K[:wells,:wells].T
                    elapsed=time.perf_counter()-start
                    if repetition:
                        timings[owner].append(elapsed)
            difference=float(np.max(abs(np.array(last['ours'])/last['tumme']-1)))
            if difference>1e-7:
                raise AssertionError((n,last,difference))
            row=dict(wells=wells,states=n*wells,threads_each=1,ours_median_s=float(np.median(timings['ours'])),
                tumme_median_s=float(np.median(timings['tumme'])),timings_s=timings,
                decay_s1=last,decay_relative_difference=difference,
                untimed_reference_kernel_assembly_s=kernel_setup,
                reference_kernel_bytes=well.kernel.nbytes*wells)
            if wells==2:
                rate_difference=max(abs(rates['ours'][0,1]-rates['tumme'][0,1]),abs(rates['ours'][1,0]-rates['tumme'][1,0]))
                if rate_difference>1e-8:
                    raise AssertionError(rate_difference)
                row['isomerization_rate_maximum_difference_s1']=float(rate_difference)
            row['speedup']=row['tumme_median_s']/row['ours_median_s']
            rows.append(row)
            print(json.dumps(row),flush=True)
    report=dict(host=platform.node(),rows=rows,
        implementation_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (root/'packages/matrix-kinetics/src/matrix_kinetics/master_equation').glob('*.py')},numerical_libraries=pools,
        reference_doi='10.5281/zenodo.7943284',
        scope='One- and two-well chemical eigenmode solution, identical finite kernels, double precision, one numerical thread each. Reference kernel assembly excluded; ours operator assembly included. Not a universal molecular speed claim.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        reference_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in reference.glob('*.py')})
    (root/'qualification/performance_tumme.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
