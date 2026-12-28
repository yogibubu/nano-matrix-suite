"""Recentered physical transverse IRC controls in common Cs coordinates.

Native SMITH functions are unchanged; local mode axes follow the IRC and
are tracked by overlap. The obsolete frozen TS Cartesian plane is not used.
"""
import json,time
import numpy as np
from scipy.optimize import linear_sum_assignment
from itertools import combinations
from qualify_pas_h2co import (
    ARCHIVE,
    CM_PER_HARTREE,
    FieldProvider,
    FormaldehydeSurface,
    MASSES,
    OUTPUT,
    REPORT,
    SonicVPT2Input,
    acquire,
    metric_jet,
    modes,
    pas_coverage_projection,
    saddle_definition,
    serial,
)
from smith_cs_path import cs_transverse_modes
from qualify_public_pes import gradient
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy


def run():
    started=time.perf_counter();record=json.loads(OUTPUT.read_text());pes=FormaldehydeSurface()
    previous=json.loads((REPORT/'h2co_elimination_validation.json').read_text());xyz=np.array(previous['saddle']['xyz_A'])
    f,v=modes(pes,xyz,MASSES);definition=saddle_definition(xyz)
    paths=json.loads((REPORT/'tiered_irc_validation.json').read_text());archive=dict(np.load(ARCHIVE))
    out=dict(schema='matrix.pas_irc_transverse.v2',tolerance_cm=10.,charts={},
        basis='local physical transverse axes tracked by overlap; fixed Cs SMITH functions; no TS Cartesian plane frozen along IRC',
        kinetic_accuracy='10 cm^-1 path energy control is a proxy; final k(T) is checked directly')
    target=REPORT/'pas_irc_transverse_validation.json'
    for kind in ['internal','cartesian']:
        controls=[];last_branch=0;last_vectors=v[:,1:]
        for i,row in enumerate(paths['charts'][kind]['points']):
            point=np.array(previous['saddle']['xyz_A']) if i==0 else np.array(next(r for r in previous['path_checks'] if r['branch']==row['branch'] and r['arc_A_sqrt_amu']==row['arc_A_sqrt_amu'])['xyz_A'])
            if i==0:local_freq=f.copy();local_vectors=v.copy();overlap=np.ones(5)
            else:
                if row['branch']!=last_branch:last_vectors=v[:,1:]
                gx=gradient(lambda x:pes(x.reshape(4,3)),point.ravel(),h=2e-5)
                tangent=gx/np.repeat(np.sqrt(MASSES),3);tangent/=np.linalg.norm(tangent)
                if kind=='internal':
                    local=cs_transverse_modes(pes,point,MASSES,definition)
                    w=np.array(local['frequencies_cm']);vectors=np.array(local['mass_weighted_vectors'])
                else:w,vectors=modes(pes,point,MASSES,tangent=tangent,step=2e-4)
                order=linear_sum_assignment(-abs(last_vectors.T@vectors))[1]
                vectors=vectors[:,order];w=w[order];overlap=np.sum(last_vectors*vectors,axis=0)
                vectors*=np.where(overlap<0,-1.,1.)[None,:]
                local_freq=np.r_[f[0],w];local_vectors=np.column_stack((tangent,vectors))
                last_vectors=vectors;last_branch=row['branch']
            provider=FieldProvider(pes,point,local_freq,local_vectors,kind,definition)
            scans=[provider.acquire(np.zeros(6),h,primary=range(1,6)) for h in [.04,.06,.08]]
            def extrap(name,a,b,ha,hb):return np.nan_to_num((hb*hb*scans[a][name]-ha*ha*scans[b][name])/(hb*hb-ha*ha))
            C=extrap('cubic',0,1,.04,.06);Q=extrap('quartic',0,1,.04,.06)
            Ccheck=extrap('cubic',1,2,.06,.08);Qcheck=extrap('quartic',1,2,.06,.08)
            H=scans[0]['reference_hessian'];metric=metric_jet(lambda u:provider.geometry(np.r_[0.,u]),MASSES,5)
            def energy(c,q,H=H,metric=metric):
                source=SonicVPT2Input(H[1:,1:]/CM_PER_HARTREE,c[1:,1:,1:]/CM_PER_HARTREE,
                    q[1:,1:,1:,1:]/CM_PER_HARTREE,*metric,'semidiagonal_model')
                return anharmonic_zero_point_energy(source)['zero_point_cm']
            reference=energy(C,Q)
            controls.append(dict(index=i,row=row,point=point,frequencies=local_freq,vectors=local_vectors,
                C=C,Q=Q,energy=energy,reference=reference,reference_step_error=energy(Ccheck,Qcheck)-reference,
                minimum_transverse_frequency_cm=float(min(local_freq[1:])),minimum_overlap=float(min(abs(overlap)))))
        primary=set(record['charts'][kind]['observable_refinement']['primary_modes']);auxiliary=set(record['charts'][kind]['observable_refinement']['auxiliary_modes'])
        spectators=set(range(1,6))-primary-auxiliary
        def assess(p,a,holdout=False):
            errors=[]
            for control in controls:
                if (control['row']['arc_A_sqrt_amu']==.385)!=holdout:continue
                model=pas_coverage_projection(control['C'],control['Q'],reaction_mode=0,primary_modes=p,auxiliary_modes=a)
                errors.append(abs(control['energy'](model['cubic'],model['quartic'])-control['reference']))
            return max(errors,default=0.)
        trace=[];initial=assess(primary,auxiliary)
        # Gradients are the inexpensive default; test at most two primary
        # stable modes systematically before purchasing any extra Hessians.
        candidates=[]
        for count in [0,1,2]:
            for chosen in combinations(range(1,6),count):
                p=set(chosen);a=set(range(1,6))-p
                candidates.append(dict(primary_modes=sorted(p),auxiliary_modes=sorted(a),
                    pilot_maximum_error_cm=assess(p,a)))
            passing=[c for c in candidates if len(c['primary_modes'])==count and c['pilot_maximum_error_cm']<=10.]
            if passing:break
        passing=[c for c in candidates if c['pilot_maximum_error_cm']<=10.]
        selected=min(passing,key=lambda c:(len(c['primary_modes']),c['pilot_maximum_error_cm'])) if passing else min(candidates,key=lambda c:c['pilot_maximum_error_cm'])
        primary=set(selected['primary_modes']);auxiliary=set(selected['auxiliary_modes']);spectators=set()
        trace=candidates
        rows=[]
        for control in controls:
            i=control['index'];provider=FieldProvider(pes,control['point'],control['frequencies'],control['vectors'],kind,definition)
            result=acquire(provider,np.zeros(6),sorted(primary),sorted(auxiliary))
            c=np.nan_to_num(result['cubic']);q=np.nan_to_num(result['quartic']);actual=control['energy'](c,q)
            rows.append(dict(index=i,branch=control['row']['branch'],arc=control['row']['arc_A_sqrt_amu'],
                independent_holdout=control['row']['arc_A_sqrt_amu']==.385,
                reference_zero_point_cm=control['reference'],actual_zero_point_cm=actual,difference_cm=actual-control['reference'],
                reference_step_change_cm=control['reference_step_error'],minimum_transverse_frequency_cm=control['minimum_transverse_frequency_cm'],
                minimum_step_mode_overlap=control['minimum_overlap'],derivative_packets=result['derivative_packets'],elapsed_s=result['elapsed_s']))
            archive[f'{kind}_{i}_local_reference_C']=control['C'];archive[f'{kind}_{i}_local_reference_Q']=control['Q']
            archive[f'{kind}_{i}_local_acquired_C']=c;archive[f'{kind}_{i}_local_acquired_Q']=q
            if i==0:
                archive[f'{kind}_0_path_qualified_C']=c;archive[f'{kind}_0_path_qualified_Q']=q
            print(kind,'local IRC',i,actual-control['reference'],flush=True)
        item=dict(primary_modes=sorted(primary),primary_modes_total=sorted({0}|primary),auxiliary_modes=sorted(auxiliary),spectator_modes=sorted(spectators),
            initial_TS_plan_pilot_error_cm=initial,promotions=trace,pilot_projection_error_cm=assess(primary,auxiliary),
            independent_projection_error_cm=assess(primary,auxiliary,True),points=rows,
            actual_holdout_passed=max(abs(r['difference_cm']) for r in rows if r['independent_holdout'])<=10.,
            primary_budget=2,primary_budget_pilot_passed=selected['pilot_maximum_error_cm']<=10.)
        out['charts'][kind]=item;target.write_text(json.dumps(serial(out),indent=2)+'\n');np.savez_compressed(ARCHIVE,**archive)
    out['elapsed_s']=time.perf_counter()-started;target.write_text(json.dumps(serial(out),indent=2)+'\n')
    return out

if __name__=='__main__':run()
