"""Independent two-well E,J assembly against the public n/s-C5H11 case.

Shared upstream RRKM measures isolate assembly/solver errors. Collision pairs
and reciprocal interwell flux are independently assembled with resident owners.
No external source is edited; every condition is checkpointed on Mac Studio.
"""
from pathlib import Path
import hashlib,json,subprocess,sys,time


def prepare(root,step):
    from me2d import rrkmEJ
    script=root/'external-me2d/examples/c5h11/c5h11_1_rrkm.py'
    v={};exec(compile(script.read_text().split('# rho(E) and k(E)')[0],str(script),'exec'),v)
    folder=root/'qualification/me2d_multiwell_20261102/data';folder.mkdir(parents=True,exist_ok=True)
    output=[]
    for species,exit_ts,product,partner in [('nc5h11','ts_ncc','H0_ncc','sc5h11'),('sc5h11','ts_scc','H0_scc','nc5h11')]:
        path=folder/f'{species}_dE{step}.dat';output.append(path)
        if path.exists():continue
        e=v['E0_'+species];temporary=path.with_suffix('.partial')
        rrkmEJ(55000,step,260,v[species],[v['ts_isom'],v[exit_ts]],
            [v['E0_ts_isom']-e,v['E0_'+exit_ts]-e],
            [v['E0_'+partner]-e,v[product]-e],[v[partner].rotB2D,0.],outf=str(temporary),verbose=False)
        temporary.replace(path)
    return output


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Verified Mac Studio required')
    root=Path(__file__).resolve().parents[2]
    sys.path[:0]=[str(root/'external-me2d'),*[str(p)for p in(root/'packages').glob('*/src')]]
    import numpy as np
    from threadpoolctl import threadpool_limits
    from me2d import ME2DMW,constants
    from compare_me2d import independent_probability,native_probability,json_text
    from matrix_kinetics.master_equation import StateMeasure,MasterEquationBuilder,BathCoupledEquation
    from matrix_kinetics.master_equation.states import HC_OVER_KB_CM_K
    from matrix_kinetics.master_equation.states import C_CM_S
    out=root/'qualification/me2d_multiwell_20261102';out.mkdir(exist_ok=True);rows=[]
    with threadpool_limits(limits=1):
        for step in [500,250]:
            files=prepare(root,step)
            for pressure in [.1,1.,10.,100.]:
                key=f'c5h11_dE{step}_dJ40_T1000_p{pressure:g}';path=out/(key+'.json')
                if path.exists():rows.append(json.loads(path.read_text()));continue
                me=ME2DMW.read_from([('w1',str(files[0]),948.38),('w2',str(files[1]),0.)],[(('w1',1),('w2',1))],dJ=40,maxE=50000,maxJ=200)
                me['w1'].set_params(1.35e-9,.5,1.,lambda E,J:32.2+.119*J,22.4)
                me['w2'].set_params(1.35e-9,.5,1.,lambda E,J:36.6+.104*J,22.1)
                blocks=[StateMeasure(name,w.Ea,np.full(w.nsiz,step),np.log(w.rhoa*step),'common upstream energy zero',('rovibrational',),w.Ja)for name,w in zip(me.names,me.wells)]
                b=MasterEquationBuilder(blocks,1000*HC_OVER_KB_CM_K/constants.cm2k)
                probability_defect=0.;rejection=None;start=time.perf_counter()
                for name,w in zip(me.names,me.wells):
                    native_p=native_probability(w,1000/constants.cm2k)
                    try:probability=independent_probability(w,1000/constants.cm2k)
                    except FloatingPointError:
                        rejection=dict(well=name,native_minimum_probability=float(native_p.min()),
                            native_negative_probability_count=int(np.sum(native_p<0)),
                            reason='supplied correlated collision model is not positive on this grid; no rates qualified')
                        break
                    probability_defect=max(probability_defect,float(np.max(abs(probability-native_p))))
                    i,j=np.triu_indices(w.nsiz,1)
                    b.add_thermal_pairs(name,i,j,probability[i,j]*w.Z*pressure*.1/constants.kb/1000)
                    b.add_sink(name,name+'_product',w.kchl[1])
                if rejection is not None:
                    row=dict(system='n/s-C5H11',step_cm=step,J_step=40,temperature_K=1000.,pressure_bar=pressure,
                        states=me.nsiz,status='collision_model_rejected',CSE_valid=False,collision_rejection=rejection)
                    path.write_text(json_text(row));rows.append(row);print('CASE_REJECTED',key,rejection,flush=True);continue
                w1,w2=me.wells;lookup={(e,j):i for i,(e,j)in enumerate(zip(w2.Ea,w2.Ja))}
                matches=[(i,lookup[(e,j)])for i,(e,j)in enumerate(zip(w1.Ea,w1.Ja))if(e,j)in lookup]
                ia,ib=np.asarray(matches,int).T
                flux=np.sqrt(w1.kchl[0][ia]*w1.rhoa[ia]*step)*np.sqrt(w2.kchl[0][ib]*w2.rhoa[ib]*step)
                b.add_isomerization('w1','w2',ia,ib,flux/(C_CM_S*step))
                equation=b.build();assembly_s=time.perf_counter()-start
                row=dict(system='n/s-C5H11',step_cm=step,J_step=40,temperature_K=1000.,pressure_bar=pressure,
                    states=me.nsiz,states_by_well=me.nsizl,probability_max_absolute_difference=probability_defect,
                    rounded_well_origins_cm=[float(w.offset0*step)for w in me.wells],assembly_s=assembly_s,
                    diagnostics=equation.diagnostics(),stationary=[])
                for source_well in [None,0,1]:
                    source=me.hpl(1000.)[2].copy()
                    if source_well is not None:
                        mask=np.zeros(me.nsiz,bool);offset=me.posl[source_well];mask[offset:offset+me.nsizl[source_well]]=True
                        source[~mask]=0.;source/=source.sum()
                    ours=equation.stationary(source)
                    native=me.solve(1000.,pressure,gguess=source,solver='LinEq,cho',bandpcrit=None,nthreads=1,maxmemGB=2.)
                    channels=np.array([ours.sink_flux[n+'_product']for n in me.names])/ours.population.sum()
                    row['stationary'].append(dict(source_well=source_well,relative_residual=ours.relative_residual,
                        channel_rates_s1=channels.tolist(),native_channel_rates_s1=list(map(float,native[1])),
                        maximum_relative_difference=float(np.max(abs(channels/native[1]-1)))))
                start=time.perf_counter();reduction=BathCoupledEquation(equation,[]).chemical_modes(maximum_iterations=500)
                row.update(CSE_s=time.perf_counter()-start,CSE_valid=reduction.valid,CSE_reason=reduction.reason,
                    CSE_separation=reduction.separation_ratio,CSE_residual=reduction.eigen_residual,
                    eigenvalues_s1=reduction.eigenvalues_s1.tolist())
                start=time.perf_counter();native=me.solve(1000.,pressure,solver='Eigen',neig=3,bandpcrit=None,nthreads=1,maxmemGB=2.)
                row['native_build_eigensolve_s']=time.perf_counter()-start
                row['native_eigenvalues_s1']=list(map(float,native[4]));row['maximum_eigenvalue_relative_difference']=float(np.max(abs(reduction.eigenvalues_s1/native[4]-1)))
                if reduction.valid:
                    values,vectors=np.linalg.eig(reduction.rates_s1);mode=np.real(vectors[:,np.argmax(values)]);mode/=mode.sum()
                    channels=np.array([reduction.product_rates_s1[n+'_product']@mode for n in me.names])
                    row['projected_product_maximum_relative_difference']=float(np.max(abs(channels/native[1]-1)))
                    row['projected_well_populations']=mode.tolist();row['native_well_populations']=list(map(float,native[3]))
                path.write_text(json_text(row));rows.append(row);print('CASE_COMPLETE',key,row['CSE_valid'],row['maximum_eigenvalue_relative_difference'],flush=True)
    sources=[Path(__file__).resolve(),*sorted((root/'packages/matrix-kinetics/src/matrix_kinetics/master_equation').glob('*.py'))]
    result=dict(host='Mac Studio di Vincenzo',new_molecular_points=0,rows=rows,
        source_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()for p in sources},
        external_revision=subprocess.check_output(['git','-C',str(root/'external-me2d'),'rev-parse','HEAD'],text=True).strip(),
        summary=dict(cases=len(rows),qualified_CSE=sum(r['CSE_valid']for r in rows),
            rejected_collision_models=sum(r.get('status')=='collision_model_rejected'for r in rows),
            maximum_stationary_relative_difference=max((s['maximum_relative_difference']for r in rows for s in r.get('stationary',[])),default=None),
            maximum_eigenvalue_relative_difference=max((r['maximum_eigenvalue_relative_difference']for r in rows if 'maximum_eigenvalue_relative_difference'in r),default=None)))
    (out/'comparison.json').write_text(json_text(result));print(json_text(result['summary']),flush=True)


if __name__=='__main__':main()
