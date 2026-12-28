"""Audit exact active angles and finite mean-path response derivatives."""
from pathlib import Path
import os,sys,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.mean_tree_bath import mean_tree_bath_jets
from matrix_dvr.schur_bath import conditional_quadratic_bath


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote scientific audit only')
    root=ROOT/'physical_mean_bath';model=base.PeriodicQuadraticBath.from_dict(json.loads((root/'d4_l0.4_r1e-06.json').read_text()))
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()));path=chart.path
    order=json.loads((root/'coordinates.json').read_text())['bath_order'];q=np.array([[.08,.03,-.02,.2],[.3,-.2,.1,.7]])
    def jet(points,second=False):
        v=model.evaluate(points,second=second);p=conditional_quadratic_bath(v['hessian'],v['hessian_first'],[15,16]);p['bath_order']=order
        return mean_tree_bath_jets(path,points,v['response'],v['response_first'],p,response_second=v.get('response_second'))
    exact=jet(q,True);angle_errors=[]
    for theta,x in zip(q,exact['geometry_A']):
        delta=path.tree.values(x)[path.active_indices]-path.reference_values[path.active_indices]-theta
        angle_errors.append(float(abs(np.arctan2(np.sin(delta),np.cos(delta))).max()))
    rows=[]
    for h in (4e-5,2e-5):
        first=[];second=[]
        for i in range(4):
            dq=np.eye(4)[i]*h;plus=jet(q+dq);minus=jet(q-dq)
            first.append(((plus['geometry_A']-minus['geometry_A'])/(2*h)).reshape(2,27))
            second.append((plus['first'][:,:,:6]-minus['first'][:,:,:6])/(2*h))
        fd1=np.stack(first,axis=-1);fd2=np.stack(second,axis=-1)
        rows.append(dict(step=h,first_max_error=float(abs(fd1-exact['first'][:,:,:4]).max()),second_q_max_error=float(abs(fd2-exact['second'][:,:,:6,:4]).max())))
    if max(angle_errors)>1e-10:raise ValueError('Physical active angle changed by the bath response')
    if rows[1]['first_max_error']>1e-7 or rows[1]['second_q_max_error']>1e-5:raise ValueError('Mean tree finite derivative mismatch')
    result=dict(active_angle_errors_radian=angle_errors,finite_difference=rows,new_QM=0,Cartesian_Taylor_expansion_used=False)
    base.save(root/'mean_tree_jet_audit.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
