"""Isolate the effect of transverse-ZPE changes with the archived LOCK model."""
from pathlib import Path
import os,sys,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
import one_lam_archive_driver as old
from matrix_rovib.lam_rotation import write_lam_rotation_surface
from matrix_rovib.lock_workflow import LOCKWorkflowRequest,run_lock_workflow


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote nuclear audit only')
    out=ROOT/'relaxed_response_refinement/one_lam_LOCK';out.mkdir(exist_ok=True)
    request=json.loads((ROOT/'one_lam_archive_request.json').read_text());request['numerical_controls']['grid_points']=2002
    data=np.load(os.environ['IA_ONE_LAM_ARCHIVE']);mass=np.array(request['isotopologues']['parent']);rows=[]
    variants=[('archived',old.transverse_zpe(data,mass,request['hessian_points']))]
    for label,name in [('current','transverse_energy_audit.json'),('anchored','anchored_transverse_energy_audit.json')]:
        report=json.loads((ROOT/'relaxed_response_refinement'/name).read_text())
        variants.append((label,[dict(q_rad=abs(np.radians(r['water_angle_degrees'])),ZPE_cm=r['model_ZPE20_cm']) for r in report['rows']]))
    for label,zpe in variants:
        folder=out/label;folder.mkdir(exist_ok=True)
        surface,equilibrium,barrier=old.make_surface(data,request,mass,old.correction_from_points(zpe))
        path=write_lam_rotation_surface(folder/'surface.npz',surface)
        result=run_lock_workflow(LOCKWorkflowRequest(surface=path,outdir=folder/'LOCK_80',j_max=1,lam_states=80,
            levels_per_j=6,workers=1,memory_budget_bytes=8*1024**3,primitive_basis='dvr',diagonalizer_backend='scipy'))
        levels=json.loads(result.levels.read_text());lo,mid,hi=np.sort([r['energy_MHz'] for r in levels['blocks']['1']])[:3]-levels['ground_energy_MHz']
        abc=np.array([mid+hi-lo,lo+hi-mid,lo+mid-hi])/2
        row=dict(case=label,Delta_DVR_MHz=(abc-equilibrium).tolist(),barrier_cm=barrier,
            levels_cm=(np.array(levels['lam_basis_energies_MHz'][:6])/29979.2458).tolist(),
            reference='Full-precision planar structure',new_QM=0,only_transverse_ZPE_changed=True)
        rows.append(row);base.save(out/'comparison.json',rows);print(json.dumps(row),flush=True)


if __name__=='__main__':main()
