"""Compare the coupled model's water-path transverse ZPE with archived Hessians."""
from pathlib import Path
import os,sys,json,numpy as np
from scipy.linalg import null_space
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
from matrix_dvr.schur_bath import conditional_quadratic_bath
from matrix_dvr.periodic_hermite import periodic_surface_from_dict


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote audit only')
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()));path=chart.path
    meta=json.loads((ROOT/'eckart_physical_mean_bath/coordinates.json').read_text())
    model=base.PeriodicQuadraticBath.from_dict(json.loads((ROOT/os.environ.get('IA_ODD_MODEL','eckart_physical_mean_bath/d4_l0.4_r1e-06.json')).read_text()))
    minimum=periodic_surface_from_dict(json.loads((ROOT/os.environ.get('IA_ODD_MINIMUM_SURFACE','physical_mean_bath/final_source_minimum_eckart/positive_w0.005_r1e-06_soft1.0.json')).read_text()))
    old=np.load(os.environ['IA_ONE_LAM_ARCHIVE']);mass=np.load(ROOT/'analytic_4D/native_source.npz')['masses_amu'];sm=np.repeat(np.sqrt(mass),3)
    rows=[];eye=np.eye(4,dtype=int);selected=np.r_[0:3,4:21]
    for k in range(5):
        x=old[f'xyz_{k}_bohr']*.529177210903
        q=path.tree.values(x)[path.active_indices]-path.reference_values[path.active_indices];q=np.arctan2(np.sin(q),np.cos(q))
        v=model.evaluate(q[None]);part=conditional_quadratic_bath(v['hessian'],v['hessian_first'],[15,16]);part['bath_order']=meta['bath_order']
        jets=mean_tree_bath_jets(path,q[None],v['response'],v['response_first'],part)
        H4=np.array([[minimum.evaluate(q[None],a+b,allow_extrapolation=True)[0] for b in eye] for a in eye])
        H=np.zeros((21,21));H[:4,:4]=H4;H[4:6,4:6]=part['explicit_hessian'][0];H[6:,6:]=part['fast_hessian'][0]
        transverse=base.transverse_zero_point_energy_grid(jets['geometry_A'],mass,jets['first'][:,:,selected],H[None,selected[:,None],selected[None,:]]/219474.6313632)
        xx=x-np.average(x,axis=0,weights=mass)
        excluded=[(np.sqrt(mass)[:,None]*np.broadcast_to(a,x.shape)).ravel() for a in np.eye(3)]
        excluded +=[(np.sqrt(mass)[:,None]*np.cross(a,xx)).ravel() for a in np.eye(3)]
        excluded +=[old[f'constraint_gradient_{k}']/sm]
        basis=null_space(np.array(excluded));ev=np.linalg.eigvalsh(basis.T@(old[f'lagrangian_hessian_{k}']/sm[:,None]/sm[None,:])@basis)
        freq=np.sqrt(ev)*5140.487143715828
        extra={};measured=ROOT/'relaxed_response_refinement/old_minimum_source.npz'
        if measured.exists():
            s=np.load(measured)
            if not np.allclose(s['q'][k],q,atol=1e-12,rtol=0):raise ValueError('Measured Schur jets use a different path')
            matched=H.copy();matched[:4,:4]=s['hessian'][k]
            audit=base.transverse_zero_point_energy_grid(jets['geometry_A'],mass,jets['first'][:,:,selected],matched[None,selected[:,None],selected[None,:]]/219474.6313632)
            extra=dict(measured_Schur_ZPE20_cm=float(audit.zero_point_cm[0]),
                measured_Schur_maximum_frequency_error_cm=float(abs(audit.frequencies_cm[0]-freq).max()))
        rows.append(dict(water_angle_degrees=float(np.degrees(q[3])),archived_ZPE20_cm=float(freq.sum()/2),
            model_ZPE20_cm=float(transverse.zero_point_cm[0]),archived_frequencies_cm=freq.tolist(),
            model_frequencies_cm=transverse.frequencies_cm[0].tolist(),**extra))
    a=rows[0]['archived_ZPE20_cm'];b=rows[0]['model_ZPE20_cm']
    for row in rows:row['relative_ZPE_error_cm']=(row['model_ZPE20_cm']-b)-(row['archived_ZPE20_cm']-a)
    report=dict(rows=rows,new_QM=0,reference='Planar source; constrained Hessians already archived')
    suffix=os.environ.get('IA_TRANSVERSE_AUDIT_NAME','transverse_energy_audit.json')
    base.save(ROOT/'relaxed_response_refinement'/suffix,report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
