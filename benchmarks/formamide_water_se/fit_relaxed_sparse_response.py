"""Fit a low-order coupling correction around an archived periodic response.

Only the water-axis correction uses higher Fourier orders. Couplings to the
remaining angles stop at total order four. The reference second jet is zero
for every correction feature. Model comparisons use held-out electronic data.
"""
from pathlib import Path
import os,sys,json,itertools,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.periodic_fields import fit_periodic_vector_field
from matrix_dvr.response_bath import PeriodicResponseQuadraticBath,AdditivePeriodicResponseField
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
from matrix_dvr.schur_bath import conditional_quadratic_bath
from audit_one_lam_reduction import rotational_constants


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote analytic fit only')
    out=ROOT/'relaxed_response_refinement';data=np.load(out/'response_sources.npz');old=np.load(os.environ['IA_ONE_LAM_ARCHIVE'])
    source=np.load(ROOT/'global_angular_chart/moving_path_source.npz');train=~source['validation'];held=source['validation']
    original=base.PeriodicQuadraticBath.from_dict(json.loads((ROOT/'eckart_physical_mean_bath/d4_l0.4_r1e-06.json').read_text()))
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()))
    meta=json.loads((ROOT/'eckart_physical_mean_bath/coordinates.json').read_text());order=np.array(meta['bath_order']);parity=meta['bath_parity']
    oldq=data['old_q'];q=np.vstack([source['q'][train],oldq]);target=np.vstack([data['source_target'][train],data['old_target']])
    residual=target-original.evaluate(q,derivatives=False)['response'];rows=[]
    mixed=[p for p in itertools.product(range(5),repeat=4) if 3<=sum(p)<=4 and p[3]>0 and sum(p[:3])>0]
    for ridge in (1e-8,1e-7,1e-6):
        powers=mixed+[(0,0,0,k) for k in range(3,11)]
        correction,audit=fit_periodic_vector_field(q,residual[None],orders=[np.zeros(4,int)],powers=powers,
            scales=[.3,.3,.3,1.],tail_lengths_radian=[.8,.8,.8,1.1],envelope_power=4,
            anchor_powers=np.empty((0,4),int),anchor_coefficients=np.empty((0,17)),component_parity=parity,
            relative_ridge=ridge,derivative_weights=[1.])
        model=PeriodicResponseQuadraticBath(original.reference_cholesky,
            AdditivePeriodicResponseField((original.response_field,correction)),original.matrix_log)
        value=model.evaluate(oldq);part=conditional_quadratic_bath(value['hessian'],value['hessian_first'],[15,16]);part['bath_order']=order
        xx=mean_tree_bath_jets(chart.path,oldq,value['response'],value['response_first'],part)['geometry_A']
        error=np.array([rotational_constants(a,source['masses_amu'])-rotational_constants(b,source['masses_amu']) for a,b in zip(xx,old['geometry_knots_A'])])
        sourcepred=model.evaluate(source['q'],derivatives=False)['response']
        row=dict(ridge=ridge,fit=audit,old_ABC_errors_MHz=error.tolist(),
            held_response_max_native=float(abs(sourcepred[held]-data['source_target'][held]).max()),
            training_response_max_native=float(abs(sourcepred[train]-data['source_target'][train]).max()),
            old_max_ABC_error_MHz=float(abs(error).max()),new_QM=0,final_DeltaVib_ready=False)
        label=f'response_sparse_r{ridge}';(out/f'{label}.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n')
        rows.append(row);base.save(out/'sparse_response_fine_comparison.json',rows);print(json.dumps(row),flush=True)


if __name__=='__main__':main()
