"""Independent chain-rule and broad-domain audit of the retained bath."""
from pathlib import Path
import itertools,json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir():sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.hermite_bath import HermiteQuadraticBath
from matrix_dvr.periodic_fields import PeriodicVectorField
from matrix_dvr.periodic_continuation import PeriodicEnvelopeMap,ContinuedPeriodicVectorField
from matrix_dvr.field_continuation import SmoothEnvelopeMap,SmoothEnvelopeBath
from matrix_dvr.bath_reparameterization import ReparameterizedBath
from matrix_dvr.retained_bath_chart import RetainedBathInternalTreeChart
from matrix_dvr.damped_periodic import DampedPeriodicHermiteSurface
from matrix_dvr.full_metric import cartesian_internal_rotation_metric


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote scientific audit only')
    out=ROOT/'global_angular_chart';src=ROOT/'analytic_4D';z=np.load(out/'analytic_transport_samples.npz')
    source=np.load(out/'physical_source.npz');extent=np.max(abs(z['q']),axis=0)
    field=PeriodicVectorField.from_dict(json.loads((out/'active_argument_degree10.json').read_text()))
    base=HermiteQuadraticBath.from_dict(json.loads((src/'hermite_bath_model_positions.json').read_text()))
    potential=DampedPeriodicHermiteSurface.from_dict(json.loads((out/'damped_periodic_case9.json').read_text()))
    grid=np.array(list(itertools.product(*([np.linspace(-np.pi/2,np.pi/2,5)]*3+[np.linspace(-np.pi,np.pi,9)]))))
    allq=np.vstack([z['q'],grid]);rows=[]
    for margin in (.1,.2):
        argument=ContinuedPeriodicVectorField(field,PeriodicEnvelopeMap(extent,margin))
        model=ReparameterizedBath(SmoothEnvelopeBath(base,SmoothEnvelopeMap(base.scale,margin)),argument)
        values=model.evaluate(allq,allow_extrapolation=True);E=potential.evaluate(allq,allow_extrapolation=True)
        effective=E+values['energy_lowering'];k=int(np.argmin(effective));probe=np.array([np.zeros(4),z['q'][12],allq[k]])
        exact=model.evaluate(probe,second=True,allow_extrapolation=True);derivatives=[]
        for h in (1e-4,5e-5):
            errors={key:0. for key in ('force','hessian','response','energy_lowering')};second_errors={key:0. for key in ('force','hessian','response')}
            for i in range(4):
                delta=np.eye(4)[i]*h
                plus=model.evaluate(probe+delta,allow_extrapolation=True);minus=model.evaluate(probe-delta,allow_extrapolation=True)
                for name in errors:
                    errors[name]=max(errors[name],float(np.max(abs((plus[name]-minus[name])/(2*h)-exact[name+'_first'][...,i]))))
                for name in second_errors:
                    second_errors[name]=max(second_errors[name],float(np.max(abs((plus[name+'_first']-minus[name+'_first'])/(2*h)-exact[name+'_second'][...,i]))))
            derivatives.append(dict(step=h,first_errors=errors,second_errors=second_errors))
        chart=RetainedBathInternalTreeChart.from_dict(json.loads((out/f'retained_bath_continued_margin{str(margin).replace(".","p")}.json').read_text()))
        # Diagonal adiabatic witnesses are diagnostics, not a substitute for
        # the coupled kinetic operator or its perturbative counterterm.
        witnesses=[]
        for index in (0,k):
            jet=chart.cartesian_jet(allq[index]);metric=cartesian_internal_rotation_metric(jet['geometry_A'],source['masses_amu'],jet['tangent'].reshape(9,3,21))
            K=metric['kinetic_cm'][4:21,4:21];L=np.linalg.cholesky(K)
            frequency=np.sqrt(np.linalg.eigvalsh(L.T@values['hessian'][index]@L))
            witnesses.append(dict(theta_degrees=np.degrees(allq[index]).tolist(),frozen_energy_cm=float(E[index]),
                quadratic_lowering_cm=float(values['energy_lowering'][index]),bath_ZPE_cm=float(.5*frequency.sum()),
                E_plus_lowering_plus_bath_ZPE_cm=float(effective[index]+.5*frequency.sum()),
                maximum_native_response=float(np.max(abs(values['response'][index])))))
        row=dict(margin_fraction=margin,source_point_count=13,analytic_replay_count=len(allq),new_QM=0,
            minimum_bath_hessian_coordinate_eigenvalue=float(np.linalg.eigvalsh(values['hessian']).min()),
            minimum_frozen_plus_quadratic_lowering_cm=float(effective[k]),minimum_degrees=np.degrees(allq[k]).tolist(),
            finite_derivative_audits=derivatives,adiabatic_witnesses=witnesses,
            spectral_convergence_qualified=False,physical_tail_accuracy_qualified=False,final_DeltaVib_ready=False)
        rows.append(row);print(json.dumps(row),flush=True)
    (out/'active_bath_reparameterization_audit.json').write_text(json.dumps(dict(cases=rows,
        retained_transverse_basis=True,physical_angles_unrestricted=True,new_QM=0),indent=2)+'\n')


if __name__=='__main__':main()
