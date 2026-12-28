"""Finite-source mean geometry response with the complete parent implicit jet.

Fits no experimental quantity. Symmetry-generated nodes are algebraic copies,
not electronic acquisitions. Nonreference second response jets are an explicit
zero local-curvature continuation model, not measured cubic information.
"""
import argparse,json,os,hashlib
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('chart','path','source','field','coordinate-audit','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--permutation',required=True,help='JSON Cartesian half-period atom permutation')
    p.add_argument('--reflection-axis',type=int,required=True)
    p.add_argument('--internal',action='store_true',help='Interpolate complete native-coordinate response jets before Cartesian realization')
    p.add_argument('--maximum-validation-error-A',type=float,help='Explicit geometry validation gate; omitted means diagnostic only')
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Verified compute host required')
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.terminal_angle_path import TerminalAnglePath
    from matrix_dvr.cartesian_response_path import CartesianResponsePath,dihedral_batch
    from matrix_dvr.periodic_shepard import PeriodicShepardHermiteField
    cfg=json.loads(a.chart.read_text());tree=InternalTreeChart(tuple(cfg['tree']['order']),tuple(map(tuple,cfg['tree']['references'])))
    q0=np.array(cfg['reference_values']);active=np.array(cfg['active_indices']);src=np.load(a.source);field=np.load(a.field)
    z=np.load(a.path);baseline=TerminalAnglePath.from_samples(tree,q0,active,z['phi_rad'],z['coordinates_A'])
    audit=json.loads(a.coordinate_audit.read_text());points=np.array([[*q[:3],row['path_angle_radian']] for q,row in zip(src['q'],audit['rows'])])
    permutation=np.array(json.loads(a.permutation),int);n=len(tree.order);d=4;nc=3*n
    if sorted(permutation.tolist())!=list(range(n)):raise ValueError('Complete atom permutation required')
    reflect=np.ones(3);reflect[a.reflection_axis]=-1
    order=src['coordinate_order'];H=src['hessian_hartree'][0];C=field['native_cubic_hartree']
    R=-np.linalg.solve(H[d:,d:],H[d:,:d]);T=np.vstack([np.eye(d),R]);implicit_second=-np.linalg.solve(H[d:,d:],np.einsum('ijk,ja,kb->iab',C[d:],T,T,optimize=True).reshape(nc-6-d,-1)).reshape(nc-6-d,d,d)
    values=[];first=[];second=[];source_first=[];source_second=[]
    for k,point in enumerate(points):
        b=baseline.evaluate(point[None],second=True);x=src['geometry_A'][k]
        primitive=tree.coordinate_jet(b['geometry_A'][0]);v=b['tangents'][0,:,:,3].ravel();acc=b['second_derivatives'][0,:,:,3,3].ravel()
        water=active[3];speed=primitive['first'][water]@v;acceleration=primitive['first'][water]@acc+np.einsum('ij,i,j->',primitive['second'][water],v,v)
        Hk=src['hessian_hartree'][k];Rk=-np.linalg.solve(Hk[d:,d:],Hk[d:,:d])
        J=np.diag([1.,1.,1.,speed]);native=tree.cartesian_jet(x);T=np.vstack([np.eye(d),Rk])
        cart_first=(native['tangent'][:,order]@T)@J
        values.append((x-b['geometry_A'][0]).ravel());first.append(cart_first-b['tangents'][0].reshape(nc,d))
        S=np.zeros((nc,d,d))
        if k==0:
            raw=np.einsum('aij,ib,jc->abc',native['second'][:,order[:,None],order[None,:]],T,T,optimize=True)
            raw+=np.einsum('ai,ijk->ajk',native['tangent'][:,order[d:]],implicit_second)
            S=np.einsum('aij,ib,jc->abc',raw,J,J,optimize=True)
            S[:,3,3]+=((native['tangent'][:,order]@T)[:,3]*acceleration)
            S-=b['second_derivatives'][0].reshape(nc,d,d)
        second.append(S)
        source_first.append(cart_first)
        source_second.append(S+b['second_derivatives'][0].reshape(nc,d,d) if k==0 else np.zeros((nc,d,d)))
    values=np.array(values);first=np.array(first);second=np.array(second)
    # The parent is exactly the supplied equilibrium geometry.
    values[0]=0.
    def make(indices,length):
        nodes={}
        for k in indices:
            for inversion in (False,True):
                for exchange in (False,True):
                    point=points[k].copy()
                    if a.internal:
                        vv=src['geometry_A'][k].copy();ff=source_first[k].reshape(n,3,d).copy();ss=source_second[k].reshape(n,3,d,d).copy()
                    else:vv=values[k].reshape(n,3).copy();ff=first[k].reshape(n,3,d).copy();ss=second[k].reshape(n,3,d,d).copy()
                    if inversion:
                        point=-point;vv=vv[permutation]*reflect;ff=-ff[permutation]*reflect[None,:,None];ss=ss[permutation]*reflect[None,:,None,None]
                    if exchange:
                        point[3]+=np.pi;vv=vv[permutation];ff=ff[permutation];ss=ss[permutation]
                    point=np.angle(np.exp(1j*point));key=tuple(np.round(point,11))
                    # The two boundary representations of pi are identical.
                    key=tuple(-np.pi if abs(abs(v)-np.pi)<1e-10 else v for v in key)
                    if a.internal:
                        target=tree.coordinate_jet(vv);base=baseline.evaluate(point[None],second=True);bx=base['geometry_A'][0];bj=tree.coordinate_jet(bx)
                        value=tree.values(vv)-tree.values(bx)
                        for j,primitive in enumerate(tree.primitives):
                            if primitive.kind=='dihedral':value[j]=np.angle(np.exp(1j*value[j]))
                        deriv=target['first']@ff.reshape(nc,d)-bj['first']@base['tangents'][0].reshape(nc,d)
                        curvature=np.zeros((nc-6,d,d))
                        if k==0:
                            value[:]=0.
                            curvature=np.einsum('ri,ist->rst',target['first'],ss.reshape(nc,d,d))+np.einsum('rij,is,jt->rst',target['second'],ff.reshape(nc,d),ff.reshape(nc,d))
                            curvature-=np.einsum('ri,ist->rst',bj['first'],base['second_derivatives'][0].reshape(nc,d,d))+np.einsum('rij,is,jt->rst',bj['second'],base['tangents'][0].reshape(nc,d),base['tangents'][0].reshape(nc,d))
                        nodes.setdefault(key,[]).append((point,value,deriv,curvature))
                    else:nodes.setdefault(key,[]).append((point,vv.ravel(),ff.reshape(nc,d),ss.reshape(nc,d,d)))
        arrays=[[],[],[],[]]
        for key,entries in nodes.items():
            arrays[0].append(key)
            for j in range(1,4):arrays[j].append(np.mean([entry[j] for entry in entries],axis=0))
        return PeriodicShepardHermiteField(*(np.array(v) for v in arrays),np.array([length]*4),3)
    train=np.flatnonzero(~src['validation']);all_ids=np.arange(len(points));reports=[]
    a.output.mkdir(parents=True,exist_ok=True)
    def geometries(model,q):
        if not a.internal:return CartesianResponsePath(baseline,model).evaluate(q)['geometry_A']
        def raw(points):
            bx=baseline.evaluate(points)['geometry_A'];delta=model.evaluate(points)
            return np.array([tree.geometry(tree.values(x)+v) for x,v in zip(bx,delta)])
        shifted=q.copy();shifted[:,3]+=np.pi
        return .5*(raw(q)+raw(shifted)[:,permutation])
    for name,length in (('short',.75),('central',1.5),('long',3.)):
        predictive=make(train,length);candidate=make(all_ids,length)
        predicted=geometries(predictive,points);final=geometries(candidate,points)
        errors=np.max(abs(predicted-src['geometry_A']),axis=(1,2));interpolation=np.max(abs(final-src['geometry_A']),axis=(1,2))
        rows=[]
        for k in np.flatnonzero(src['validation']):rows.append(dict(source_index=int(k),maximum_Cartesian_error_A=float(errors[k])))
        probes=np.array([[.2,-.1,.15,.7],[0.,0.,0.,0.]])
        g=dict(geometry_A=geometries(candidate,probes))
        shifted=probes.copy();shifted[:,3]+=np.pi;swap=geometries(candidate,shifted)
        exchange_error=float(abs(swap-g['geometry_A'][:,permutation]).max())
        primitive_error=float(abs(np.angle(np.exp(1j*(np.array([tree.values(xx)[active] for xx in g['geometry_A']])-np.column_stack([dihedral_batch(g['geometry_A'],tree.primitives[i].atoms) for i in active]))))).max())
        record=dict(tag=name,length_radian=length,coordinate_representation='native_internal' if a.internal else 'Cartesian',held_out=rows,maximum_interpolation_error_A=float(interpolation.max()),exchange_geometry_error_A=exchange_error,batch_primitive_error_radian=primitive_error,
            original_source_count=len(points),training_sources=len(train),symmetry_generated_nodes=len(candidate.nodes),nonreference_second_response_jets='explicit zero local-curvature continuation model',full_parent_modes_retained=21,field_modes_removed=False,new_QM=0)
        record['qualified_for_propagation']=bool(a.maximum_validation_error_A is not None and a.maximum_validation_error_A>0 and all(r['maximum_Cartesian_error_A']<=a.maximum_validation_error_A for r in rows))
        record['maximum_accepted_validation_error_A']=a.maximum_validation_error_A
        artifact=a.output/(name+'.json');artifact.write_text(json.dumps(candidate.to_dict(),indent=2)+'\n')
        record['artifact_sha256']=hashlib.sha256(artifact.read_bytes()).hexdigest()
        reports.append(record);print(json.dumps(record),flush=True)
        if exchange_error>1e-8 or primitive_error>1e-10:raise ValueError('Response geometry symmetry or primitive convention failed')
    (a.output/'result.json').write_text(json.dumps(dict(new_QM=0,models=reports,scope='Analytic Cartesian mean response; no claim of final DVR/SE convergence'),indent=2)+'\n')


if __name__=='__main__':main()
