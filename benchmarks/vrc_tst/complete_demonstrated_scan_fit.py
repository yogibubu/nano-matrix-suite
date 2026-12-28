"""Apply the demonstrated radial-scan completion with molecular input bindings.

ScanCurve, ScanPatch and ScanCompletedPairInteraction are the existing owners.
The original curve candidates, deletion score, support and slope rules remain
unchanged. Orthogonal molecular images are input bindings of the same charts.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def complete(source,parent_path,output,frame_atoms,groups,operations,*,include_acquired_knots=False):
    host_identity()
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import BOHR_ANGSTROM
    from matrix_kinetics.capture_scan_patch import body_pose,ScanChart,ScanCurve,ScanPatch,ScanCompletedPairInteraction
    if include_acquired_knots:
        from matrix_kinetics.capture_scan_patch import acquired_knot_radial_grid
    from matrix_core import atomic_json_write,sha256_file
    data=np.load(source)
    if 'xyz_angstrom' in data:
        x,frames,y,held=(data[k] for k in ('xyz_angstrom','frames','observations','held'))
    else:
        x,frames,held=data['xyz'],data['frames'],data['held']
        y=np.column_stack((data['energies'][:,0],data['derivatives'][:,0]))
    train=np.setdiff1d(np.arange(len(x)),held);target_atoms,partner_atoms=map(tuple,groups)
    if len(partner_atoms)!=2 or y.shape[1]!=6:raise ValueError('the demonstrated five-dimensional diatomic-partner profile is required')
    parent=PairResidualInteraction.from_dict(json.loads(parent_path.read_text()))
    pose=body_pose(x,frame_atoms,partner_atoms)
    orientation_groups={}
    for i in train:orientation_groups.setdefault(tuple(np.round(pose[i,3:],7)),[]).append(int(i))
    lines=set()
    for group in orientation_groups.values():
        group=np.array(group,int)
        if len(group)<3:continue
        for left,i in enumerate(group):
            for j in group[left+1:]:
                v=pose[j,:3]-pose[i,:3];length=np.linalg.norm(v)
                if length<.02:continue
                u=v/length;delta=pose[group,:3]-pose[i,:3]
                distance=np.linalg.norm(delta-np.outer(delta@u,u),axis=1)
                members=tuple(int(k) for k in group[distance<1.e-7])
                if len(members)>=3:lines.add(members)
    lines=[line for line in sorted(lines) if not any(set(line)<set(other) for other in lines)]
    if not lines:raise ValueError('the demonstrated completion requires acquired fixed-orientation radial scans')
    output.mkdir(parents=True,exist_ok=True)
    request=dict(schema='matrix.vrc.demonstrated-scan-completion.v1',source_sha256=sha256_file(source),
        parent_sha256=sha256_file(parent_path),driver_sha256=sha256_file(__file__),
        frame_atoms=list(map(int,frame_atoms)),fragment_atoms=[list(map(int,g)) for g in groups],
        operations=[np.asarray(r).tolist() for r in operations],training_lines=[list(line) for line in lines],
        controls_used_for_curve_selection=False,new_electronic_points=0)
    if include_acquired_knots:
        request.update(parent_restriction='257 analytic samples plus acquired radial knots',
            authorization='User explicitly approved inclusion of the acquired radial knots in the analytic parent restriction')
    if (output/'request.json').exists() and json.loads((output/'request.json').read_text())!=request:
        raise ValueError('demonstrated scan bindings or observations changed')
    atomic_json_write(output/'request.json',request,allow_nan=False)
    def frame_basis(xyz):
        o,a,p=frame_atoms;u=xyz[a]-xyz[o];u/=np.linalg.norm(u)
        v=xyz[p]-xyz[o];v-=u*(v@u);v/=np.linalg.norm(v)
        return np.stack((u,v,np.cross(u,v)))
    patches=[];diagnostics=[]
    for line in lines:
        members=np.array(line,int);ref=x[members[0]].copy();basis=frame_basis(ref)
        body_atoms=(ref[list(target_atoms)]-ref[frame_atoms[0]])@basis.T
        locations=pose[members,:3];u=locations[-1]-locations[0];u/=np.linalg.norm(u)
        linepoint=locations[0];delta=body_atoms-linepoint
        perpendicular=delta-np.outer(delta@u,u)
        atom=int(np.argmin(np.linalg.norm(perpendicular,axis=1)))
        origin=linepoint+u*((body_atoms[atom]-linepoint)@u)
        if np.mean((locations-origin)@u)<0:u*=-1
        _,_,axes=np.linalg.svd(u[None],full_matrices=True)
        position_axes=np.column_stack((u,axes[1:].T))
        direction=pose[members[0],3:];_,_,axes=np.linalg.svd(direction[None],full_matrices=True)
        direction_axes=axes[1:].T
        chart=ScanChart(frame_atoms,partner_atoms,origin,position_axes,direction,direction_axes)
        q,jac=chart.jets(x);members=members[np.argsort(q[members,0])]
        if np.any(np.diff(q[members,0])<1.e-8):continue
        local_jac=np.einsum('nka,nap->nkp',frames[members],jac[members])
        jet=np.linalg.solve(local_jac,y[members,1:,None])[:,:,0]
        selection=[]
        if len(members)>=4:
            for coordinate in ('inverse','R'):
                for curvature in ('pchip','minimum-jerk'):
                    errors=[]
                    for omitted in range(1,len(members)-1):
                        retained=np.delete(np.arange(len(members)),omitted)
                        candidate=ScanCurve(q[members[retained],0],y[members[retained],0],
                            jet[retained,0],jet[retained,1:],coordinate=coordinate,curvature=curvature)
                        ee,gg=candidate.jets(q[members[omitted:omitted+1]])
                        errors.append(np.r_[ee[0]-y[members[omitted],0],
                            local_jac[omitted]@gg[0]-y[members[omitted],1:]])
                    norm=np.linalg.norm(np.asarray(errors)/1.e-4,axis=1)
                    score=float(np.where(norm<=1,norm**2,2*norm-1).mean()/6)
                    selection.append(dict(coordinate=coordinate,curvature=curvature,training_cv=score))
            chosen=min(selection,key=lambda row:row['training_cv'])
        else:chosen=dict(coordinate='inverse',curvature='pchip')
        electronic=ScanCurve(q[members,0],y[members,0],jet[:,0],jet[:,1:],
                             coordinate=chosen['coordinate'],curvature=chosen['curvature'])
        lo,hi=q[members[0],0],q[members[-1],0];width=(hi-lo)/4
        radius=(acquired_knot_radial_grid(lo,hi,width,q[members,0]) if include_acquired_knots
                else np.linspace(lo-width,hi+width,257))
        xyz=np.repeat(ref[None],len(radius),axis=0)
        u_global=u@basis;xyz[:,partner_atoms]+=(radius-q[line[0],0])[:,None,None]*u_global
        qq,jj=chart.jets(xyz);f=np.zeros((len(radius),5,len(ref),3))
        for k in range(3):f[:,k,partner_atoms,k]=1.
        bond=ref[partner_atoms[1]]-ref[partner_atoms[0]]
        for k in range(2):
            angular_axis=direction_axes[:,k]@basis
            f[:,3+k,partner_atoms[1]]=np.cross(angular_axis,bond)/BOHR_ANGSTROM
        f=f.reshape(len(radius),5,-1);pe=[];pg=[]
        for geometry in xyz:
            ee,gg=parent.cartesian_energy_gradient(geometry);pe.append(ee);pg.append(gg.ravel())
        parameter_gradient=np.einsum('nka,na->nk',f,np.array(pg))
        parent_local=np.linalg.solve(np.einsum('nka,nap->nkp',f,jj),parameter_gradient[:,:,None])[:,:,0]
        restricted=ScanCurve(radius,pe,parent_local[:,0],parent_local[:,1:])
        active=(q[train,0]>lo-width)&(q[train,0]<hi+width);distance=np.linalg.norm(q[train,1:],axis=1)
        separated=active&(distance>1.e-7)
        support=.45*float(distance[separated].min()) if separated.any() else .3
        images=[];offsets=[];center=body_atoms.mean(0)
        for operation in operations:
            operation=np.asarray(operation,float);shift=center-center@operation
            signs=np.diag(operation)
            if np.allclose(operation,np.diag(np.sign(signs)),atol=1.e-12,rtol=0) and np.linalg.norm(shift)<1.e-10:
                image=ScanChart(frame_atoms,partner_atoms,origin,position_axes,direction,direction_axes,
                                tuple(np.sign(signs).tolist()))
            else:
                # The same native chart after an orthogonal molecular image:
                # (r R + t - o) == (r - (o-t) R^T) R.
                image=ScanChart(frame_atoms,partner_atoms,(origin-shift)@operation.T,
                    operation@position_axes,direction@operation.T,operation@direction_axes)
            images.append(image);offsets.append(float(np.linalg.norm(image.features(ref[None])[0,1:])))
        stabilizer=sum(offset<1.e-7 for offset in offsets)
        if not stabilizer:raise ValueError('molecular image set must contain the identity')
        for offset in offsets:
            if offset>=1.e-7:support=min(support,.45*offset)
        patches.extend(ScanPatch(image,electronic,restricted,support,width,tuple(map(int,members)),1./stabilizer) for image in images)
        diagnostics.append(dict(training_indices=members.tolist(),interval=[float(lo),float(hi)],support=support,
            transition_width=width,selected_curve=chosen,curve_candidates=selection,symmetry_images=len(images),
            **(dict(parent_sample_count=len(radius),acquired_parent_knots_included=True) if include_acquired_knots else {})))
    if not patches:raise ValueError('no nondegenerate acquired radial scans')
    field=ScanCompletedPairInteraction(parent,tuple(patches));atomic_json_write(output/'model.json',field.to_dict(),allow_nan=False)
    field=ScanCompletedPairInteraction.from_dict(json.loads((output/'model.json').read_text()))
    prediction=field.predict_jets(x,frames);error=abs(prediction-y)
    np.savez_compressed(output/'predictions.npz',prediction=prediction,error=error)
    report=dict(scans=diagnostics,potential_id=field.potential_id,model_sha256=sha256_file(output/'model.json'),
        training_E=float(error[train,0].max()),training_G=float(error[train,1:].max()),
        validation_E=float(error[held,0].max()),validation_G=float(error[held,1:].max()),
        sample_accuracy_pass=bool(error.max()<=1.e-4),physical_field_qualified=False,
        controls_used_for_curve_selection=False,new_electronic_points=0)
    atomic_json_write(output/'report.json',report,allow_nan=False);print(json.dumps(report),flush=True)
    return field


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('reference',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();r=a.reference.resolve()
    model=json.loads((r/'pair_residual_scan_monotone/model.json').read_text())
    first=model['patches'][0]['chart'];frame=tuple(first['frame_atoms']);partner=tuple(first['partner_atoms'])
    atoms=model['parent']['pair']['atoms'];ids=np.array(model['parent']['pair']['fragment_ids'])
    groups=tuple(tuple(np.flatnonzero(ids==i).tolist()) for i in range(2))
    complete(r/'independent_capture/qm_observations.npz',r/'pair_residual_all_pairs/model.json',
             a.output.resolve(),frame,groups,(np.eye(3),np.diag([1.,1.,-1.])))
