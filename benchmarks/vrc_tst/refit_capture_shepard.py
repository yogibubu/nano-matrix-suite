"""Approved fixed-data Shepard--Hermite fit, coupled overlaps and shape checks.

No electronic callbacks. Eleven local construction neighbors, QR curvature
estimates, one source-linked radial curvature, SLSQP 500 x at most eight
constraint exchanges. Excluded labels are read only in final validation.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from two_molecular_reactions import host_identity


def ray_geometry(patch,data,radii):
    from matrix_kinetics.capture_pes import BOHR_ANGSTROM
    chart=patch.chart;ref=data['xyz'][patch.training_indices[0]]
    o,a,p=chart.frame_atoms
    u=ref[a]-ref[o];u/=np.linalg.norm(u)
    v=ref[p]-ref[o];v-=u*(v@u);v/=np.linalg.norm(v)
    axes=np.stack((u,v,np.cross(u,v)));signs=np.array(chart.reflection)
    xyz=np.repeat(ref[None],len(radii),axis=0);partner=list(chart.partner_atoms)
    xyz[:,partner[0]]=ref[o]+((chart.origin+np.asarray(radii)[:,None]*chart.position_axes[:,0])*signs)@axes
    bond=np.linalg.norm(ref[partner[1]]-ref[partner[0]])
    xyz[:,partner[1]]=xyz[:,partner[0]]+bond*(chart.direction*signs)@axes
    velocity=np.zeros_like(ref);velocity[partner]=(chart.position_axes[:,0]*signs)@axes/BOHR_ANGSTROM
    return xyz,np.broadcast_to(velocity.ravel(),(len(radii),1,ref.size))


def radial_signs(patch,radii):
    rec=patch.electronic.record;nodes=np.array(rec['radii']);sign=[];margin=[]
    ref=np.zeros((len(radii),5));ref[:,0]=radii
    rg=patch.electronic.jets(ref)[1][:,0]
    for r,g in zip(radii,rg):
        i=min(len(nodes)-2,max(0,int(np.searchsorted(nodes,r,side='right')-1)))
        sec=(rec['energies'][i+1]-rec['energies'][i])/(nodes[i+1]-nodes[i])
        l,rr=rec['radial'][i:i+2]
        if sec!=0 and sec*l>=0 and sec*rr>=0:
            sign.append(np.sign(sec));margin.append(1e-8*min(abs(l),abs(rr)))
        else:sign.append(np.sign(g));margin.append(1e-8*abs(g))
    return np.array(sign),np.array(margin)


def run(name,output_root):
    host=host_identity()
    from scipy.optimize import minimize,LinearConstraint,minimize_scalar,brentq
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics.capture_shepard import fit_local_shepard,ShepardCaptureResidual
    from matrix_kinetics.capture_local_radial import SignedLocalRadialCorrection
    from matrix_kinetics.capture_pes import FragmentAngularGramChart,BOHR_ANGSTROM
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_smith.fragment_response import relative_rigid_fragment_tangent_frames
    previous=Path('/Users/vincenzobarone/CodexRuns/bane-faithful-reference-20261211')/name
    source=previous/'fit_root_followed/endpoints.npz'
    oldroot=Path('/Users/vincenzobarone/CodexRuns/bane-hermite-covered-20261211')/name
    roles=json.loads((oldroot/'request.json').read_text());data=np.load(source)
    held=data['held'];train=np.setdiff1d(np.arange(len(data['xyz'])),held)
    if sha256_file(source)!=roles['observations_sha256'] or data['ids'][train].tolist()!=roles['training_ids'] or data['ids'][held].tolist()!=roles['excluded_ids']:
        raise ValueError('frozen data or roles changed')
    out=output_root/name;out.mkdir(parents=True,exist_ok=True)
    request=dict(schema='matrix.vrc.shepard-hermite-protocol.v1',host=host,
        source_sha256=sha256_file(source),roles_sha256=sha256_file(oldroot/'request.json'),
        construction_count=len(train),excluded_count=len(held),new_qm=0,
        energy_gate=1e-4,gradient_gate=1e-4,neighbors=11,partition_power=3,
        local_solver='scaled QR with ridge 1e-10',global_solver='SLSQP',maxiter=500,maxcycles=8,
        local_damping='exp(-distance_squared/(2*eleventh_neighbor_distance_squared))',
        curvature_parameters=len(train),overlap_objective='unit theta prior plus mean weighted local energy/gradient disagreement in gate units',
        shape_priors='unchanged acquired endpoint-compatible monotonicity and reference turning branches',
        driver_sha256=sha256_file(__file__),controls_used_for_fit=False,
        owner_sha256=sha256_file(sys.modules[ShepardCaptureResidual.__module__].__file__))
    manifest=out/'request.json'
    if manifest.exists() and json.loads(manifest.read_text())!=request:raise ValueError('protocol changed; preserve checkpoint')
    atomic_json_write(manifest,request,allow_nan=False)
    common=SignedLocalRadialCorrection.from_dict(json.loads((oldroot/'common_field.json').read_text()))
    groups=common.basis.chart.fragment_atoms;chart=FragmentAngularGramChart(groups)
    cache=np.load(oldroot/'training.npz');q,dq,target,op=(cache[a] for a in ('q','dq','target','envelope'))
    units=np.r_[roles['radial_span'],np.ones(q.shape[1]-1)]
    xyz=data['xyz'][train];_,jac=chart.jets(xyz)
    radial=np.zeros_like(xyz);unit=xyz[:,list(groups[1])].mean(1)-xyz[:,list(groups[0])].mean(1)
    unit/=np.linalg.norm(unit,axis=1)[:,None];radial[:,list(groups[1])]=unit[:,None,:]/BOHR_ANGSTROM
    rv=np.einsum('na,nap->np',radial.reshape(len(xyz),-1),jac)
    baseline=out/'baseline_residual.json'
    if baseline.exists():res=ShepardCaptureResidual.from_dict(json.loads(baseline.read_text()))
    else:
        f,meta=fit_local_shepard(q,dq,target,op,units,roles['permutations'],rv)
        res=ShepardCaptureResidual(f,units,tuple(map(tuple,roles['permutations'])),roles['envelope_normalization'],roles['envelope_scale'],roles['envelope_power'])
        atomic_json_write(baseline,res.to_dict(),allow_nan=False);np.savez_compressed(out/'local_fit.npz',**meta)
    field=ScanCompletedPairInteraction(PairResidualInteraction(common,chart,res),())
    pred=res.predict(q,dq);err=abs(np.column_stack(pred)-target)
    atomic_json_write(out/'nodal_preflight.json',dict(energy_max=float(err[:,0].max()),gradient_max=float(err[:,1:].max()),passed=bool(err.max()<=1e-4)),allow_nan=False)
    if err.max()>1e-4:raise ValueError('cardinal construction preflight failed')
    print(json.dumps(dict(case=name,stage='cardinal preflight passed',E=float(err[:,0].max()),G=float(err[:,1:].max()))),flush=True)
    objective_path=out/'overlap_objective.npz'
    if objective_path.exists():
        ob=np.load(objective_path);hh=ob['hessian'];bb=ob['linear']
    else:
        # Midpoints of the undirected eleven-neighbor graph, geometry only.
        z=q/units;distance=np.sum((z[:,None]-z[None])**2,axis=2);edges=set()
        for i in range(len(z)):
            for j in np.argsort(distance[i],kind='stable')[1:12]:edges.add(tuple(sorted((i,int(j)))))
        mid=[];partner=list(groups[1])
        for i,j in sorted(edges):
            v=xyz[i].copy();c=(xyz[i,partner].mean(0)+xyz[j,partner].mean(0))/2
            d1=xyz[i,partner[1]]-xyz[i,partner[0]];d2=xyz[j,partner[1]]-xyz[j,partner[0]]
            direction=d1/np.linalg.norm(d1)+d2/np.linalg.norm(d2)
            if np.linalg.norm(direction)<1e-12:raise ValueError('antipodal midpoint requires explicit chart treatment')
            direction/=np.linalg.norm(direction);bond=np.linalg.norm(d1)
            v[partner[0]]=c-.5*bond*direction;v[partner[1]]=c+.5*bond*direction;mid.append(v)
        mid=np.array(mid);frames=relative_rigid_fragment_tangent_frames(mid,groups)
        mq,mj=chart.jets(mid);mdq=np.einsum('nka,nap->nkp',frames,mj)
        hh,bb=res.overlap_objective(mq,mdq);hh+=np.eye(len(train))
        np.savez_compressed(objective_path,hessian=hh,linear=bb,xyz=mid)
    print(json.dumps(dict(case=name,stage='overlap objective assembled')),flush=True)
    original=ScanCompletedPairInteraction.from_dict(json.loads((previous/'qualification/final_scan_complete/model.json').read_text()))
    rays=[];seen=set()
    for patch in original.patches:
        key=tuple(patch.training_indices)
        if key in seen:continue
        seen.add(key);nodes=np.array(patch.electronic.record['radii'])
        radii=np.unique(np.r_[nodes,np.linspace(nodes[0],nodes[-1],257)])
        rays.append([patch,radii])
    history=[];theta=np.zeros(len(train));shape_ok=False
    def derivative(patch,r):
        xx,fr=ray_geometry(patch,data,np.atleast_1d(r))
        return field.predict_jets(xx,fr)[:,1]
    def shape_matrix():
        mats=[];rhs=[]
        for patch,radii in rays:
            xx,fr=ray_geometry(patch,data,radii);qq,jj=chart.jets(xx);dd=np.einsum('nka,nap->nkp',fr,jj)
            ev,gv,a=res.predict(qq,dd,True)
            base=common.predict_jets(xx,fr)[:,1]+gv[:,0]-a[:,1]@res.field.theta
            sign,margin=radial_signs(patch,radii)
            mats.append(sign[:,None]*a[:,1]/1e-4);rhs.append((margin-sign*base)/1e-4)
        return np.concatenate(mats),np.concatenate(rhs)
    for cycle in range(8):
        report_path=out/f'cycle{cycle}.json';solution_path=out/f'cycle{cycle}.npz'
        a,b=shape_matrix()
        if report_path.exists():
            report=json.loads(report_path.read_text());theta=np.load(solution_path)['theta']
            additions=report['added_radii']
        else:
            initial=theta.copy();scale=max(1.,np.linalg.norm(bb),np.linalg.norm(hh,ord=np.inf))
            start=time.monotonic()
            result=minimize(lambda v:(.5*v@hh@v+bb@v)/scale,initial,
                jac=lambda v:(hh@v+bb)/scale,method='SLSQP',
                constraints=[LinearConstraint(a,b,np.inf)],options=dict(maxiter=500,ftol=1e-12,disp=True))
            theta=result.x;res.field.theta=theta
            np.savez_compressed(solution_path,theta=theta,matrix=a,rhs=b)
            additions=[];checks=[]
            for patch,radii in rays:
                # Refine every adjacent verification interval on the analytic PES.
                dense=np.unique(np.r_[radii,(radii[1:]+radii[:-1])/2])
                signs,margins=radial_signs(patch,dense);slack=signs*derivative(patch,dense)-margins
                extra=list(dense[slack < -1e-12]);minimum=float(slack.min())
                # Bounded searches around all sampled local slack minima.
                for j in range(1,len(dense)-1):
                    if slack[j]<=slack[j-1] and slack[j]<=slack[j+1]:
                        def fun(r):
                            s,m=radial_signs(patch,np.array([r]));return float(s[0]*derivative(patch,r)[0]-m[0])
                        opt=minimize_scalar(fun,bounds=(dense[j-1],dense[j+1]),method='bounded',options={'xatol':1e-10})
                        minimum=min(minimum,float(opt.fun))
                        if opt.fun < -1e-12:extra.append(float(opt.x))
                additions.append(sorted(set(extra)));checks.append(dict(minimum_derivative_slack=minimum,queries=len(dense)))
            report=dict(cycle=cycle,success=bool(result.success),message=str(result.message),iterations=int(result.nit),
                seconds=time.monotonic()-start,minimum_constraint_slack=float((a@theta-b).min()),
                objective=float(.5*theta@hh@theta+bb@theta),added_radii=additions,adaptive_checks=checks)
            atomic_json_write(report_path,report,allow_nan=False)
        res.field.theta=theta;history.append(report)
        print(json.dumps(dict(case=name,stage='shape solve',**report)),flush=True)
        if not any(additions):shape_ok=bool(report['success']);break
        if not report['success']:break
        for ray,extra in zip(rays,additions):ray[1]=np.unique(np.r_[ray[1],extra])
    atomic_json_write(out/'model.json',field.to_dict(),allow_nan=False)
    # Full original validator is the sole E/G/force qualification, unchanged.
    view=out/'original_validation';view.mkdir(exist_ok=True)
    final=view/'pair_residual_scan_monotone';final.mkdir(exist_ok=True)
    shutil.copyfile(out/'model.json',final/'model.json')
    runtime=Path(__import__('matrix_kinetics').__file__).resolve().parent.parent
    if not (view/'pair_runtime').exists():(view/'pair_runtime').symlink_to(runtime)
    obs=view/'independent_capture';obs.mkdir(exist_ok=True)
    np.savez_compressed(obs/'qm_observations.npz',xyz_angstrom=data['xyz'],frames=data['frames'],
        observations=np.column_stack((data['energies'][:,0],data['derivatives'][:,0])),held=held,ids=data['ids'])
    archive=Path('/Users/vincenzobarone/CodexRuns/bane-revision-20261209')
    for label in ('correct_pair_residual.py','complete_pair_scans.py','validate_corrected_pair.py'):shutil.copyfile(archive/label,view/label)
    with (view/'validator.log').open('w') as log:
        code=subprocess.run([sys.executable,str(view/'validate_corrected_pair.py')],cwd=view,stdout=log,stderr=subprocess.STDOUT).returncode
    validation=json.loads((final/'validation.json').read_text())
    from audit_capture_scan_junctions import run as audit
    audit(previous,out,out/'junction_audit')
    extrema=[]
    for patch,_ in rays:
        nodes=np.array(patch.electronic.record['radii']);dense=np.unique(np.r_[nodes,np.linspace(nodes[0],nodes[-1],2049)])
        g=derivative(patch,dense);roots=[]
        for j in np.flatnonzero(g[:-1]*g[1:]<0):
            roots.append(float(brentq(lambda r:float(derivative(patch,r)[0]),dense[j],dense[j+1],xtol=1e-11)))
        nodal=np.array(patch.electronic.record['radial']);expected=int(np.count_nonzero(nodal[:-1]*nodal[1:]<0))
        extrema.append(dict(training_indices=list(patch.training_indices),derivative_roots=roots,
            expected_nodal_turns=expected,extra_detected=len(roots)>expected,scope='two acquired radial rays; not a global five-dimensional certificate'))
    passed=bool(code==0 and shape_ok and not any(r['extra_detected'] for r in extrema))
    status=dict(completed=True,passed=passed,shape_converged=shape_ok,solver_history=history,
        validation=validation,extrema=extrema,model_sha256=sha256_file(out/'model.json'),
        released_for_vrc_or_md=passed,new_qm=0,controls_used_for_fit=False,
        all_values_and_force_terms_from_one_scalar_PES=True)
    atomic_json_write(out/'status.json',status,allow_nan=False)
    print(json.dumps(dict(case=name,completed=True,passed=passed,validation=validation,extrema=extrema)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name',choices=('h2s_oh','syn_vinyl_alcohol_cn'));p.add_argument('output',type=Path)
    a=p.parse_args();run(a.name,a.output.resolve())
