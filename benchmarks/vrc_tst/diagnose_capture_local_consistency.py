"""Read-only algebra and geometry audit of frozen Shepard local models.

No solve, model replacement, hyperparameter selection, or electronic callback.
Compare the stored local fit equations with the evaluated scalar function.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def quantiles(a):
    a=np.asarray(a)
    return dict(zip(('min','median','p90','p99','max'),map(float,np.quantile(a,[0,.5,.9,.99,1]))))


def run(root,name):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics.capture_shepard import ShepardCaptureResidual
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    source=Path('/Users/vincenzobarone/CodexRuns/bane-faithful-reference-20261211')/name
    old=Path('/Users/vincenzobarone/CodexRuns/bane-hermite-covered-20261211')/name
    case=root/name;out=case/'local_consistency';out.mkdir(exist_ok=True)
    request=json.loads((case/'request.json').read_text());data=np.load(source/'fit_root_followed/endpoints.npz')
    if sha256_file(source/'fit_root_followed/endpoints.npz')!=request['source_sha256']:raise ValueError('QM changed')
    protected=[case/'baseline_residual.json',case/'model.json',case/'cycle0.npz',case/'request.json',old/'training.npz',source/'fit_root_followed/endpoints.npz']
    hashes={str(p):sha256_file(p) for p in protected}
    baseline=ShepardCaptureResidual.from_dict(json.loads((case/'baseline_residual.json').read_text()))
    parent=ScanCompletedPairInteraction.from_dict(json.loads((case/'model.json').read_text())).parent
    f=baseline.field;cache=np.load(old/'training.npz');q,dq,op,target=(cache[k] for k in ('q','dq','envelope','target'))
    n=len(q);pimages=baseline.symmetry_permutations
    xs=np.concatenate([q[:,p]/baseline.input_scale for p in pimages])
    ts=np.concatenate([dq[:,:,p]/baseline.input_scale for p in pimages])
    en=target[:,0]/op[:,0,0]
    gn=(target[:,1:]-op[:,1:,0]*en[:,None])/op[:,0,0,None]
    es=np.tile(en,len(pimages));gs=np.tile(gn,(len(pimages),1))
    neighbors=np.load(case/'local_fit.npz')['neighbors']
    held=data['held'];tr=np.setdiff1d(np.arange(len(data['xyz'])),held)
    if len(tr)!=n:raise ValueError('role mismatch')
    # Local fit vs evaluation on exactly the eleven construction neighbors.
    undamped=[];damped=[];damping_changes=[];conditions=[];tangent_conditions=[];widths=[];quadraticnorm=[];amplitude_ratios=[]
    node_influence=np.zeros(len(f.nodes));control_details=[];proposed_matrix_identity=[]
    cq,cj=parent.chart.jets(data['xyz'][held]);cdq=np.einsum('nka,nap->nkp',data['frames'][held],cj)
    cop=baseline._envelope.envelope_operator(cq,cdq)
    common=parent.pair.predict_jets(data['xyz'][held],data['frames'][held])
    observed=np.column_stack((data['energies'][held,0],data['derivatives'][held,0]))
    components=np.zeros((len(held),4,6));weighttails=[]
    for perm in pimages:
        x=cq[:,perm]/baseline.input_scale;dx=cdq[:,:,perm]/baseline.input_scale
        w,dw,_,_,_,_=f.local_jets(x,dx)
        node_influence+=w.sum(0)/len(pimages)
        delta=x[:,None]-f.nodes
        z=np.einsum('pnd,ndk->pnk',delta,f.tangent)
        hz=np.einsum('nij,pnj->pni',f.second,z)
        damping=np.exp(-.5*np.sum(delta*delta,axis=2)/f.lengths**2)
        le=np.einsum('pnd,nd->pn',delta,f.first)
        qe=.5*np.einsum('pnk,pnk->pn',z,hz)
        lg=np.broadcast_to(f.first,(len(x),)+f.first.shape)
        qg=np.einsum('ndk,pnk->pnd',f.tangent,hz)
        local_terms=[(np.broadcast_to(f.values,(len(x),len(f.values))),np.zeros_like(lg)),
            (damping*le,damping[:,:,None]*(lg-delta*(le/f.lengths**2)[:,:,None])),
            (damping*qe,damping[:,:,None]*(qg-delta*(qe/f.lengths**2)[:,:,None]))]
        for k,(e,g) in enumerate(local_terms):
            value=np.einsum('pn,pn->p',w,e)
            deriv=np.einsum('pn,pnd,pkd->pk',w,g,dx)+np.einsum('pnk,pn->pk',dw,e)
            components[:,k+1,0]+=cop[:,0,0]*value/len(pimages)
            components[:,k+1,1:]+=(cop[:,1:,0]*value[:,None]+cop[:,0,0,None]*deriv)/len(pimages)
        weighttails.append(np.sum(w*(np.sqrt(np.sum(delta*delta,axis=2))>f.lengths),axis=1))
    components[:,0]=common
    prediction=components.sum(1);actual=parent.pair.predict_jets(data['xyz'][held],data['frames'][held])+np.column_stack(baseline.predict(cq,cdq))
    np.testing.assert_allclose(prediction,actual,atol=2e-13,rtol=2e-13)
    for idx in sorted(set([int(np.argmax(abs(prediction-observed)[:,0])),int(np.argmax(abs(prediction-observed)[:,1:].max(1)))])):
        weights=[]
        for perm in pimages:
            x=cq[idx:idx+1,perm]/baseline.input_scale
            w=f.local_jets(x,np.empty((1,0,x.shape[1])))[0][0]/len(pimages)
            weights.append(w)
        ww=np.sum(weights,axis=0);top=np.argsort(ww)[-5:][::-1]
        control_details.append(dict(source_index=int(held[idx]),source_id=str(data['ids'][held[idx]]),
            qm=observed[idx].tolist(),prediction=prediction[idx].tolist(),
            components=dict(zip(('physical_mean','local_constants','local_linear','local_quadratic'),components[idx].tolist())),
            top_local_nodes=[dict(node=int(j),weight=float(ww[j]),source_index=int(tr[f.source_ids[j]]),
                source_id=str(data['ids'][tr[f.source_ids[j]]]),local_curvature_norm=float(np.linalg.norm(f.second[j])),
                local_gradient_norm=float(np.linalg.norm(f.first[j]))) for j in top]))
    for i,nn in enumerate(neighbors):
        delta=xs[nn]-xs[i];z=delta@f.tangent[i];dz=ts[nn]@f.tangent[i]
        hz=z@f.second[i];l=delta@f.first[i];qu=.5*np.sum(z*hz,axis=1)
        grad=f.first[i]+hz@f.tangent[i].T
        eg=np.column_stack((es[i]+l+qu,np.einsum('nd,nkd->nk',grad,ts[nn])))
        distance=np.sum(delta*delta,axis=1);damping=np.exp(-.5*distance/f.lengths[i]**2)
        egd=np.column_stack((es[i]+damping*(l+qu),np.einsum('nd,nkd->nk',
            damping[:,None]*(grad-delta*((l+qu)/f.lengths[i]**2)[:,None]),ts[nn])))
        # Restore the physical residual envelope at each neighbor before errors.
        ids=f.source_ids[nn];a=op[ids,0,0];da=op[ids,1:,0]
        def physical(v):return np.column_stack((a*v[:,0],da*v[:,0,None]+a[:,None]*v[:,1:]))
        expect=np.column_stack((es[nn],gs[nn]))
        undamped.append(abs(physical(eg)-physical(expect)))
        damped.append(abs(physical(egd)-physical(expect)))
        damping_changes.append(abs(physical(egd)-physical(eg)))
        tangent_conditions.append(float(np.linalg.cond(ts[i]@f.tangent[i])))
        ij=[(a,b) for a in range(z.shape[1]) for b in range(a,z.shape[1])]
        ae=np.stack([z[:,a]*z[:,b]*(.5 if a==b else 1.) for a,b in ij],-1)
        ag=np.stack([(z[:,a,None]*dz[:,:,b] if a==b else z[:,a,None]*dz[:,:,b]+z[:,b,None]*dz[:,:,a]) for a,b in ij],-1)
        # Algebraic verification of the proposed assembly only: use stored H,
        # never solve a replacement model. Include D and envelope in the same
        # scalar basis and its physical directional derivatives.
        ddamping=-damping[:,None]*np.einsum('nd,nkd->nk',delta,ts[nn])/f.lengths[i]**2
        basis_e=damping[:,None]*ae
        basis_g=damping[:,None,None]*ag+ddamping[:,:,None]*ae[:,None,:]
        physical_e=a[:,None]*basis_e
        physical_g=da[:,:,None]*basis_e[:,None,:]+a[:,None,None]*basis_g
        design=np.concatenate((physical_e[:,None,:],physical_g),axis=1)
        off_e=es[i]+damping*l
        off_g=damping[:,None]*np.einsum('d,nkd->nk',f.first[i],ts[nn])+ddamping*l[:,None]
        offset=physical(np.column_stack((off_e,off_g)))
        coefficient=np.array([f.second[i,aa,bb] for aa,bb in ij])
        rebuilt=offset+design@coefficient
        proposed_matrix_identity.append(float(abs(rebuilt-physical(egd)).max()))
        aa=np.concatenate((ae[:,None,:],ag),axis=1).reshape(-1,len(ij));sc=np.linalg.norm(aa,axis=0);sc=np.where(sc>0,sc,1.)
        sv=np.linalg.svd(aa/sc,compute_uv=False);conditions.append(float(sv[0]/sv[-1]))
        widths.append(damping.min());quadraticnorm.append(float(np.linalg.norm(f.second[i])))
        amplitude_ratios.append(float(np.max(a)/np.min(a)))
    undamped=np.array(undamped);damped=np.array(damped);damping_changes=np.array(damping_changes)
    def errors(a):return dict(energy=quantiles(a[:,:,0]),gradient=quantiles(a[:,:,1:].max(2)))
    report=dict(schema='matrix.vrc.read-only-local-consistency.v1',host=host,case=name,
        no_fit=True,no_qm=True,models_unchanged=all(sha256_file(Path(p))==h for p,h in hashes.items()),
        protected_sha256=hashes,local_fit_equations='undamped quadratic E/G',local_evaluation='constant plus Gaussian-damped linear/quadratic E/G',
        eleventh_neighbor_damping=quantiles(widths),
        construction_neighbor_errors_undamped=errors(undamped),construction_neighbor_errors_damped=errors(damped),
        physical_change_from_damping_only=errors(damping_changes),
        proposed_full_operator_matrix_identity_error=max(proposed_matrix_identity),
        proposed_matrix_used_for_refitting=False,
        local_scaled_QR_condition=quantiles(conditions),tangent_condition=quantiles(tangent_conditions),
        neighborhood_envelope_amplitude_ratio=quantiles(amplitude_ratios),
        local_curvature_norm=quantiles(quadraticnorm),control_weight_outside_local_fit_radius=quantiles(np.mean(weighttails,axis=0)),
        control_component_reconstruction_error=float(abs(prediction-actual).max()),worst_controls=control_details,
        control_targets_used_for_fitting_or_selection=False)
    np.savez_compressed(out/'neighbor_diagnostic.npz',undamped_errors=undamped,damped_errors=damped,damping_changes=damping_changes,
        qr_conditions=conditions,tangent_conditions=tangent_conditions,node_control_influence=node_influence,control_components=components,
        prediction=prediction,observed=observed,held=held)
    atomic_json_write(out/'diagnosis.json',report,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k not in ('worst_controls','protected_sha256')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('name');a=p.parse_args();run(a.root,a.name)
