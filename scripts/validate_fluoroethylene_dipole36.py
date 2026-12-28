"""Independent frozen 36-point validation; never launch QM or refit a field."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_field import ResidentFluoroethyleneField
from fluoroethylene_reference import write_frozen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--labels',nargs='+',default=['curvilinear_fit_derivative_only','rectilinear_fit_derivative_only'])
    p.add_argument('--report-name',default='dipole_validation36_report.json')
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve()
    proposal_path=root/'proposed_dipole_validation36.json'
    digest=hashlib.sha256(proposal_path.read_bytes()).hexdigest()
    if digest!=(root/'proposed_dipole_validation36.sha256').read_text().strip():
        raise ValueError('frozen validation proposal changed')
    plan=json.loads(proposal_path.read_text())
    acquired_path=root/'dipole_validation36_acquired.json'
    acquired=json.loads(acquired_path.read_text())
    if acquired['plan_sha256']!=digest:raise ValueError('acquisition/proposal mismatch')
    points=plan['points'];actual=acquired['points']
    if len(points)!=36 or set(actual)!={point['name'] for point in points}:
        raise ValueError('all and only the 36 planned points are required')
    q=np.array([point['q_curvilinear'] for point in points])
    dip=np.array([actual[point['name']]['dipole_debye'] for point in points])
    energy=np.array([actual[point['name']]['energy_cm'] for point in points])
    gradient=np.array([actual[point['name']]['gradient_curvilinear_cm'] for point in points])
    for point in points:
        value=actual[point['name']]
        if not np.array_equal(value['q_curvilinear'],point['q_curvilinear']):
            raise ValueError('acquired point coordinates changed')
        if hashlib.sha256((root/(point['name']+'.fchk')).read_bytes()).hexdigest()!=value['fchk_sha256']:
            raise ValueError('acquired electronic checkpoint changed')
    def contrast(values):
        # Explicit sign-row/level lookup, independent of JSON dictionary order.
        index={(point['sign_row'],point['target_level']):i for i,point in enumerate(points)}
        rows=np.array([(values[index[row,'minus']]+values[index[row,'plus']]
            -2*values[index[row,'zero']])/3 for row in range(12)])
        return dict(mean_D=np.mean(rows,axis=0).tolist(),sign_row_values_D=rows.tolist())
    models={}
    for label in a.labels:
        with np.load(root/f'field_{label}.npz') as data:
            chart=str(data['polynomial_chart']) if 'polynomial_chart' in data else 'rectilinear'
        field=ResidentFluoroethyleneField(root,label,chart)
        if chart=='curvilinear':model_q=q;jac=None
        else:
            s,jval=field.geometry.valence(q);x,j=field.geometry.embedded(s)
            model_q=(x-field.geometry.origin).reshape(len(q),18)@field.geometry.left.T
            jac=np.einsum('ij,pjk->pik',field.geometry.left,
                np.einsum('paik,pkl->pail',j,jval).reshape(len(q),18,12))
        predicted=field.dipole(model_q);dv=field.potential(model_q)-energy
        dg=field.potential.gradient(model_q)
        if jac is not None:dg=np.einsum('pi,pij->pj',dg,jac)
        dg-=gradient;dd=predicted-dip
        pc=contrast(predicted);observed=contrast(dip)
        models[label]=dict(field_sha256=hashlib.sha256((root/f'field_{label}.npz').read_bytes()).hexdigest(),
            dipole_RMSE_components_D=np.sqrt(np.mean(dd**2,axis=0)).tolist(),
            dipole_maximum_components_D=np.max(abs(dd),axis=0).tolist(),
            energy_RMSE_cm=float(np.sqrt(np.mean(dv**2))),energy_maximum_cm=float(np.max(abs(dv))),
            gradient_RMSE_cm=float(np.sqrt(np.mean(dg**2))),gradient_maximum_cm=float(np.max(abs(dg))),
            predicted_contrast=pc,contrast_error_D=(np.array(pc['mean_D'])-observed['mean_D']).tolist(),
            points=[dict(name=point['name'],dipole_error_D=dd[i].tolist(),energy_error_cm=float(dv[i]),
                gradient_maximum_cm=float(np.max(abs(dg[i])))) for i,point in enumerate(points)])
    report=dict(host=host,driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        plan_sha256=digest,acquisition_sha256=hashlib.sha256(acquired_path.read_bytes()).hexdigest(),
        independent_point_count=36,observed_contrast=contrast(dip),models=models,
        scope='Independent validation before any refit. Neither field is changed; no automatic electronic enrichment. '
            'The finite contrast probes the harmonic overtone quartic trace through degree four, '
            'with higher-order aliases; it is not an exact anharmonic transition moment. '
            'No new global accuracy threshold is inferred from the original eight local controls.')
    if Path(a.report_name).name!=a.report_name:raise ValueError('report name must be a filename')
    write_frozen(root/a.report_name,report)
    for label,value in models.items():
        print('INDEPENDENT DMS',label,'RMSE D',value['dipole_RMSE_components_D'],
            'contrast error D',value['contrast_error_D'],flush=True)


if __name__=='__main__':main()
