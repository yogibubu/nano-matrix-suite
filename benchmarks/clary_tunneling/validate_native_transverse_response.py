"""Scalar derivative, rigid covariance and independent derivative-step controls."""
from pathlib import Path
import json,socket
import numpy as np
from scipy.spatial.transform import Rotation
import qualify_native_transverse_response as qualification
import qualify_oh_ch4_local_native_rates as comparison


def run(case):
    fitted,base,raw,owner,folder,source=qualification.build(case);b=qualification.baseline.oh.BOHR_TO_ANGSTROM
    checks=[];rigid=[]
    for arc in (-.3,.3):
        xyz=np.array(next(r['xyz_A'] for r in source if r['arc_A_sqrt_amu']==arc));p=fitted(xyz)
        step=5e-6;g=np.zeros(xyz.size);h=np.zeros((xyz.size,xyz.size))
        for i,delta in enumerate(np.eye(xyz.size)*step):
            plus=fitted(xyz+delta.reshape(xyz.shape));minus=fitted(xyz-delta.reshape(xyz.shape))
            g[i]=(plus.energy_hartree-minus.energy_hartree)/(2*step)*b
            h[:,i]=(plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*step)*b
        checks.append(dict(arc=arc,gradient_error=float(np.max(abs(g-p.gradient_hartree_per_bohr))),
            Hessian_error=float(np.max(abs(h-p.hessian_hartree_per_bohr2)))))
        rotation=Rotation.from_rotvec([.3,-.2,.1]).as_matrix();q=fitted(xyz@rotation+1.7)
        t=np.kron(np.eye(len(xyz)),rotation.T)
        rigid.append(dict(arc=arc,energy_error_cm=float((q.energy_hartree-p.energy_hartree)*qualification.baseline.oh.CM_PER_HARTREE),
            gradient_covariance_error=float(np.max(abs(q.gradient_hartree_per_bohr-t@p.gradient_hartree_per_bohr))),
            Hessian_covariance_error=float(np.max(abs(q.hessian_hartree_per_bohr2-t@p.hessian_hartree_per_bohr2@t.T)))))
    if any(r['gradient_error']>1e-7 or r['Hessian_error']>1e-5 for r in checks):raise ValueError('scalar derivative check failed')
    if any(abs(r['energy_error_cm'])>1e-5 or r['Hessian_covariance_error']>1e-7 for r in rigid):raise ValueError('rigid covariance failed')
    # Reacquire only resident-model derivatives at half both prescribed steps.
    # The original source and its complete rate reference remain cached.
    half=folder/'half_step';half.mkdir(parents=True,exist_ok=True)
    qualification.configure(case,owner,half)
    comparison.identity_extra_files.append(Path(__file__).resolve())
    original=comparison.acquire_tiered_anharmonic
    def halved(*args,**kwargs):
        kwargs['steps']*=.5;return original(*args,**kwargs)
    comparison.acquire_tiered_anharmonic=halved
    try:
        fields=comparison.acquire_fields(fitted,raw)
        if fields['failed']:raise ValueError('half-step fields failed')
        comparison.rates()
    finally:comparison.acquire_tiered_anharmonic=original
    first=json.loads((folder/'complete_rate_comparison.json').read_text())
    second=json.loads((half/'complete_rate_comparison.json').read_text())
    change=np.array(second['rates']['native_partition'])/first['rates']['native_partition']-1
    result=dict(case=case,scalar_derivative_checks=checks,rigid_covariance_checks=rigid,
        relative_rate_change_on_halving_steps=change.tolist(),maximum_relative_rate_change=float(np.max(abs(change))),
        new_source_observations=0,qualified=bool(np.max(abs(change))<.01))
    (folder/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['qualified']:raise ValueError('resident numerical derivatives affect rates by more than 1 percent')
    print('POSITIVE_TRANSVERSE_VALIDATION',case,result,flush=True)


if __name__=='__main__':
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('verified compute host required')
    import sys
    for case in sys.argv[1:] or ['OH_CH4','H_NH3']:run(case)
