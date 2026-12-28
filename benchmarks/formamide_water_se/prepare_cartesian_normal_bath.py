"""Prepare a mass-independent normal-bundle source from the existing full jets.

No electronic evaluation or source-point selection occurs here. This changes
the transverse embedding and transforms the scalar force jet accordingly.
The result is an alternative local model, not an adopted isotope correction.
"""
from pathlib import Path
import hashlib,json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir():sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.retained_bath_chart import RetainedBathInternalTreeChart
from matrix_dvr.cartesian_normal_bath import cartesian_normal_frame,linear_cartesian_force_jet


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Scientific numerical work must run remotely')
    out=ROOT/'cartesian_normal_bath';out.mkdir(exist_ok=True)
    angular=ROOT/'global_angular_chart';p=np.load(angular/'physical_source.npz')
    chart=RetainedBathInternalTreeChart.from_dict(json.loads((angular/'retained_bath_continued_margin0p1.json').read_text()))
    q=p['displacement'][:,p['active_indices']];tree=chart.path.tree
    rows=[];fields={k:[] for k in ('frame','frame_first','path_first','path_second','cartesian_gradient','cartesian_hessian','force','force_first','hessian')}
    for k,theta in enumerate(q):
        jet=chart.cartesian_jet(theta);D=jet['tangent'].reshape(9,3,21);DD=jet['second'].reshape(9,3,21,21)
        frame=cartesian_normal_frame(jet['geometry_A'],D[:,:,4:],path_tangents=D[:,:,:4],transverse_first=DD[:,:,4:,:4])
        native=tree.coordinate_jet(p['geometry_A'][k]);g=p['gradient_hartree'][k];H=p['hessian_hartree'][k]
        converted=linear_cartesian_force_jet(g,H,native['first'],native['second'],frame['frame'])
        cg=native['first'].T@g
        ch=native['first'].T@H@native['first']+np.einsum('i,iab->ab',g,native['second'])
        Q=frame['frame'].reshape(27,17);Q1=frame['frame_first'].reshape(27,17,4)
        g1=np.einsum('abi,a->bi',Q1,cg)+Q.T@ch@D[:,:,:4].reshape(27,4)
        for key,value in dict(frame=frame['frame'],frame_first=frame['frame_first'],path_first=D[:,:,:4],
                path_second=DD[:,:,:4,:4],cartesian_gradient=cg,cartesian_hessian=ch,
                force=converted['force'],force_first=g1,hessian=converted['hessian']).items():fields[key].append(value)
        rows.append(dict(index=k,validation=bool(p['validation'][k]),theta_degrees=np.degrees(theta).tolist(),
            geometry_source_error_A=float(np.max(abs(jet['geometry_A']-p['geometry_A'][k]))),
            orthogonality_error=frame['orthogonality_error'],
            hessian_minimum_hartree_per_A2=float(np.linalg.eigvalsh(converted['hessian']).min()),
            maximum_response_A=float(np.max(abs(np.linalg.solve(converted['hessian'],converted['force']))))))
    errors=[]
    for theta in (np.zeros(4),q[9],np.radians([20.,-30.,10.,80.])):
        jet=chart.cartesian_jet(theta);D=jet['tangent'].reshape(9,3,21);DD=jet['second'].reshape(9,3,21,21)
        exact=cartesian_normal_frame(jet['geometry_A'],D[:,:,4:],path_tangents=D[:,:,:4],transverse_first=DD[:,:,4:,:4])
        for step in (1e-4,5e-5):
            error=0.
            for i in range(4):
                values=[]
                for sign in (-1,1):
                    j=chart.cartesian_jet(theta+sign*step*np.eye(4)[i])
                    values.append(cartesian_normal_frame(j['geometry_A'],j['tangent'].reshape(9,3,21)[:,:,4:])['frame'])
                error=max(error,float(np.max(abs((values[1]-values[0])/(2*step)-exact['frame_first'][:,:,:,i]))))
            errors.append(dict(theta_degrees=np.degrees(theta).tolist(),step=step,maximum_frame_first_error=error))
    source_sha=hashlib.sha256((angular/'physical_source.npz').read_bytes()).hexdigest()
    np.savez_compressed(out/'source.npz',q=q,geometry_A=p['geometry_A'],validation=p['validation'],reference=p['reference'],
        energy_hartree=p['energy_hartree'],masses_amu=p['masses_amu'],**{k:np.array(v) for k,v in fields.items()})
    report=dict(schema='matrix.benchmark.cartesian_normal_bath_source.v1',new_QM=0,source_sha256=source_sha,
        source_count=13,bath_dimension=17,source_rows=rows,frame_derivative_audits=errors,
        mass_independent_frame=True,connection_term_retained=True,full_field_modes_removed=False,
        final_DeltaVib_ready=False,physical_continuation_qualified=False)
    (out/'source_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    if min(r['hessian_minimum_hartree_per_A2'] for r in rows)<=0:raise ValueError('Linear Cartesian transverse source is unstable')
    if max(r['maximum_frame_first_error'] for r in errors if r['step']==5e-5)>1e-5:raise ValueError('Analytic normal-frame derivative audit failed')


if __name__=='__main__':main()
