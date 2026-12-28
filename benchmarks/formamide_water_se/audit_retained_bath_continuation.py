"""Audit explicit periodic auxiliary continuation without narrowing angles."""
from pathlib import Path
import itertools,json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir():sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.retained_bath_chart import RetainedBathInternalTreeChart
from matrix_dvr.internal_tree import MovingInternalTreeChart
from matrix_dvr.periodic_continuation import PeriodicEnvelopeMap,ContinuedPeriodicVectorField
from matrix_dvr.full_metric import cartesian_internal_rotation_metric


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote scientific audit only')
    out=ROOT/'global_angular_chart';z=np.load(out/'analytic_transport_samples.npz')
    source=np.load(out/'physical_source.npz');q=z['q'];d=4
    base=RetainedBathInternalTreeChart.from_dict(json.loads((out/'retained_bath_geometry_degree8.json').read_text()))
    extent=np.max(abs(q),axis=0);grid=np.array(list(itertools.product(*([np.linspace(-np.pi/2,np.pi/2,5)]*3+[np.linspace(-np.pi,np.pi,9)]))))
    old=base.internal_jets(q);rows=[]
    for margin in (.1,.2):
        mapping=PeriodicEnvelopeMap(extent,margin)
        wrap=lambda f:ContinuedPeriodicVectorField(f,mapping)
        path=MovingInternalTreeChart(base.path.tree,base.path.reference_values,base.path.active_indices,wrap(base.path.path_field))
        model=RetainedBathInternalTreeChart(path,base.reference_effective_frame,
            *[wrap(f) for f in (base.active_bath_field,base.frame_log_field,base.bath_curvature_field)])
        filename=out/f'retained_bath_continued_margin{str(margin).replace(".","p")}.json'
        filename.write_text(json.dumps(model.to_dict(),indent=2)+'\n')
        model=RetainedBathInternalTreeChart.from_dict(json.loads(filename.read_text()))
        same=model.internal_jets(q);wide=model.internal_jets(grid)
        singular=np.linalg.svd(wide['first'],compute_uv=False)
        a=model.path.active_indices;b=model.path.bath_indices;values=model.path.path_field.evaluate(grid);failures=[]
        for k,theta in enumerate(grid):
            natural=model.path.reference_values.copy();natural[a]+=theta;natural[b]+=values[k]
            try:model.path.tree.geometry(natural)
            except ValueError as exc:failures.append(dict(degrees=np.degrees(theta).tolist(),error=str(exc)))
        # Compare analytic derivatives with independent differences of finite
        # local Cartesian geometries, including both retained bath sectors.
        probes=[np.zeros(4),q[12],np.array([.7,-.6,.4,1.3])]
        finite=[];metric_minima=[]
        for theta in probes:
            jet=model.cartesian_jet(theta)
            metric=cartesian_internal_rotation_metric(jet['geometry_A'],source['masses_amu'],jet['tangent'].reshape(9,3,21),jet['second'].reshape(9,3,21,21))
            metric_minima.append(float(np.linalg.eigvalsh(metric['covariant_metric']).min()))
            selected=[0,3,4,19,20];steps=[]
            for h in (1e-4,5e-5):
                maximum_first=maximum_second=0.
                for index in selected:
                    shift=np.eye(21)[index]*h
                    def geometry(delta):return model.geometry(theta+delta[:d],delta[d:]).reshape(-1)
                    xp,xm=geometry(shift),geometry(-shift);x0=jet['geometry_A'].reshape(-1)
                    maximum_first=max(maximum_first,float(np.max(abs((xp-xm)/(2*h)-jet['tangent'][:,index]))))
                    maximum_second=max(maximum_second,float(np.max(abs((xp-2*x0+xm)/h**2-jet['second'][:,index,index]))))
                steps.append(dict(step=h,maximum_first_error_A=maximum_first,maximum_second_error_A=maximum_second))
            finite.append(dict(theta_degrees=np.degrees(theta).tolist(),steps=steps))
        # Angular seam is periodic through the derivative orders used here.
        seam=np.array([[.1,-.08,.05,-np.pi],[.1,-.08,.05,np.pi]])
        seamjet=model.internal_jets(seam)
        row=dict(margin_fraction=margin,physical_domain_degrees=[[-90,90]]*3+[[-180,180]],
            source_first_jet_change=float(np.max(abs(same['first']-old['first']))),
            source_second_jet_change=float(np.max(abs(same['second']-old['second']))),
            wide_minimum_internal_singular=float(singular[:,-1].min()),
            wide_maximum_internal_condition=float(np.max(singular[:,0]/singular[:,-1])),
            geometry_failures=failures[:10],geometry_failure_count=len(failures),
            minimum_audited_full_mass_metric_eigenvalue=min(metric_minima),
            seam_first_jet_difference=float(np.max(abs(seamjet['first'][0]-seamjet['first'][1]))),
            seam_second_jet_difference=float(np.max(abs(seamjet['second'][0]-seamjet['second'][1]))),
            finite_cartesian_audit=finite,physical_tail_accuracy_qualified=False,new_QM=0,final_DeltaVib_ready=False)
        rows.append(row);print(json.dumps(row),flush=True)
    (out/'retained_bath_continuation_audit.json').write_text(json.dumps(dict(cases=rows,
        auxiliary_continuation_is_explicit=True,physical_angles_not_restricted=True,new_QM=0),indent=2)+'\n')


if __name__=='__main__':main()
