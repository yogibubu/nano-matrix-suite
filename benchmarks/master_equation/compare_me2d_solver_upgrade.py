"""Paired same-host solver timings with unchanged public E,J molecular inputs.

Baseline owner modules are saved from the preceding Git revision, not rebuilt
from a differently discretized model. Reference scientific sources are never
modified. Each case is checkpointed separately.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json,subprocess,sys,time


def load_baseline(root):
    modules=[]
    for name in ['network','solvers']:
        filename=root/'qualification/me2d_solver_20261102/baseline_source'/(name+'.py')
        key='matrix_kinetics.master_equation._baseline_'+name
        spec=importlib.util.spec_from_file_location(key,filename);module=importlib.util.module_from_spec(spec)
        sys.modules[key]=module;spec.loader.exec_module(module);modules.append(module)
    return modules


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Verified Mac Studio required')
    root=Path(__file__).resolve().parents[2]
    sys.path[:0]=[str(root/'external-me2d'),*[str(p)for p in(root/'packages').glob('*/src')]]
    import numpy as np
    from threadpoolctl import threadpool_limits
    from me2d import ME2D,constants
    from compare_me2d import prepare,independent_probability,native_probability,json_text
    from matrix_kinetics.master_equation import StateMeasure,MasterEquationBuilder,BathCoupledEquation
    from matrix_kinetics.master_equation.states import HC_OVER_KB_CM_K
    parser=argparse.ArgumentParser();parser.add_argument('--quick',action='store_true');parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--output-name',default='me2d_solver_20261102');a=parser.parse_args()
    out=root/'qualification'/a.output_name;out.mkdir(exist_ok=True)
    source_paths=[Path(__file__).resolve(),*sorted((root/'packages/matrix-kinetics/src/matrix_kinetics/master_equation').glob('*.py'))]
    identity=dict(source_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()for p in source_paths},
        external_revision=subprocess.check_output(['git','-C',str(root/'external-me2d'),'rev-parse','HEAD'],text=True).strip(),
        repeats=a.repeats,quick=a.quick,threads=1)
    marker=out/'identity.json'
    if marker.exists() and json.loads(marker.read_text())!=identity:raise ValueError('Benchmark source changed; preserve checkpoints and use a new output name')
    marker.write_text(json_text(identity))
    baseline_network,baseline_solvers=load_baseline(root)
    pairs=[('chf3',1500.,1.),('nc3h7',1000.,.1)] if a.quick else [(s,t,p)for s,temps in [('chf3',[1500.,2000.]),('nc3h7',[1000.])]for t in temps for p in [.1,1.,10.,100.]]
    grids=[(250,20)] if a.quick else [(500,40),(250,40),(250,20)]
    rows=[]
    with threadpool_limits(limits=1):
        for step,dj in grids:
            for system,T,p in pairs:
                key=f'{system}_dE{step}_dJ{dj}_T{T:g}_p{p:g}';path=out/(key+'.json')
                if path.exists():rows.append(json.loads(path.read_text()));continue
                me=ME2D.read_from(str(prepare(root,system,step)),dJ=dj,maxE=50000,maxJ=250 if system=='chf3' else 200)
                if system=='chf3':z=7.94e-10*(T/1000)**.18;ae=lambda E,J:8.03*(T/1000)+J*.212*(T/1000)**.6;aj=8.90*(T/1000)**.5
                else:z=1.07e-9;ae=lambda E,J:22.8+J*.254;aj=9.91
                me.set_params(z,.5,1.,ae,aj);kT=T/constants.cm2k
                probability=independent_probability(me,kT)
                defect=float(np.max(abs(probability-native_probability(me,kT))))
                state=StateMeasure(system,me.Ea,np.full(me.nsiz,step),np.log(me.rhoa*step),'upstream rovibronic ground',('rovibrational',),me.Ja)
                converted=T*HC_OVER_KB_CM_K/constants.cm2k;frequency=z*p*.1/constants.kb/T
                i,j=np.triu_indices(me.nsiz,1);down=probability[i,j]*frequency;source=me.hpl(T)[2]
                def build(builder_type):
                    b=builder_type([state],converted);b.add_thermal_pairs(system,i,j,down)
                    for ch,rate in enumerate(me.kchl):b.add_sink(system,'P'+str(ch+1),rate)
                    return b.build()
                row=dict(system=system,temperature_K=T,pressure_bar=p,step_cm=step,J_step=dj,states=me.nsiz,
                    probability_max_absolute_difference=defect,repeats=a.repeats,threads=1)
                for label,builder_type in [('baseline',baseline_network.MasterEquationBuilder),('current',MasterEquationBuilder)]:
                    build_times=[];solve_times=[];stationary=None;equation=None
                    for repeat in range(a.repeats):
                        start=time.perf_counter();equation=build(builder_type);build_times.append(time.perf_counter()-start)
                        start=time.perf_counter();stationary=equation.stationary(source);solve_times.append(time.perf_counter()-start)
                    row[label+'_build_s']=float(np.median(build_times));row[label+'_stationary_s']=float(np.median(solve_times))
                    channels=np.array(list(stationary.sink_flux.values()))/stationary.population.sum()
                    row[label+'_stationary_channels_s1']=channels.tolist();row[label+'_stationary_residual']=float(stationary.relative_residual)
                    if label=='current':
                        times=[];reduction=None
                        for repeat in range(a.repeats):
                            start=time.perf_counter();reduction=BathCoupledEquation(equation,[]).chemical_modes(maximum_iterations=500);times.append(time.perf_counter()-start)
                        row.update(current_CSE_s=float(np.median(times)),current_CSE_valid=bool(reduction.valid),
                            current_CSE_reason=reduction.reason,current_CSE_residual=float(reduction.eigen_residual),
                            current_CSE_separation=float(reduction.separation_ratio))
                        if reduction.valid:
                            row['current_decay_s1']=float(-reduction.eigenvalues_s1[0]);row['current_decay_channels_s1']=[float(reduction.product_rates_s1['P'+str(ch+1)][0])for ch in range(me.nchan)]
                native_times=[];native_stationary_times=[]
                for repeat in range(a.repeats):
                    start=time.perf_counter();native=me.solve(T,p,solver='InvIter,cho,rtol=1e-10,rtol_norm=1e-9,maxit=500',bandpcrit=None,nthreads=1,maxmemGB=2.);native_times.append(time.perf_counter()-start)
                    start=time.perf_counter();native_stat=me.solve(T,p,solver='LinEq,cho',gguess=source,bandpcrit=None,nthreads=1,maxmemGB=2.);native_stationary_times.append(time.perf_counter()-start)
                row.update(native_decay_s1=float(native[0]),native_decay_channels_s1=list(map(float,native[1])),
                    native_build_decay_s=float(np.median(native_times)),native_build_stationary_s=float(np.median(native_stationary_times)))
                row['stationary_change']=float(np.max(abs(np.array(row['current_stationary_channels_s1'])/row['baseline_stationary_channels_s1']-1)))
                row['stationary_external_difference']=float(np.max(abs(np.array(row['current_stationary_channels_s1'])/native_stat[1]-1)))
                if row['current_CSE_valid']:row['decay_external_difference']=row['current_decay_s1']/native[0]-1
                row['stationary_solver_speedup']=row['baseline_stationary_s']/row['current_stationary_s']
                row['assembly_speedup']=row['baseline_build_s']/row['current_build_s']
                row['current_stationary_to_native_ratio']=(row['current_build_s']+row['current_stationary_s'])/row['native_build_stationary_s']
                row['current_decay_to_native_ratio']=(row['current_build_s']+row['current_CSE_s'])/row['native_build_decay_s']
                path.write_text(json_text(row));rows.append(row);print('CASE_COMPLETE',key,row['current_CSE_valid'],row.get('decay_external_difference'),flush=True)
    summary=dict(cases=len(rows),qualified_CSE=sum(r['current_CSE_valid']for r in rows),
        maximum_stationary_external_difference=max(r['stationary_external_difference']for r in rows),
        maximum_decay_external_difference=max(abs(r.get('decay_external_difference',0))for r in rows),
        median_stationary_solver_speedup=float(np.median([r['stationary_solver_speedup']for r in rows])),
        median_assembly_speedup=float(np.median([r['assembly_speedup']for r in rows])),
        median_stationary_to_native_ratio=float(np.median([r['current_stationary_to_native_ratio']for r in rows])),
        median_decay_to_native_ratio=float(np.median([r['current_decay_to_native_ratio']for r in rows])))
    result=dict(summary=summary,rows=rows,host='Mac Studio di Vincenzo',new_molecular_points=0,**identity)
    (out/('quick_comparison.json'if a.quick else 'comparison.json')).write_text(json_text(result));print(json_text(summary),flush=True)


if __name__=='__main__':main()
