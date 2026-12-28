"""Independent scalar identities and half-step complete ethane rate control."""
import json,shutil,socket
import numpy as np
from scipy.spatial.transform import Rotation
import qualify_ethane_native_response as driver


def run():
    if socket.gethostname()!='Mac.homenet.telecomitalia.it':raise RuntimeError('verified compute host required')
    build=driver.response.build
    checks=[];rigid=[];destination=None
    def validated_build(case,**kwargs):
        nonlocal destination
        fitted,base,raw,owner,folder,source=build(case,**kwargs)
        destination=folder;b=driver.prep.common.BOHR_TO_ANGSTROM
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
            rigid.append(dict(arc=arc,energy_error_cm=float((q.energy_hartree-p.energy_hartree)*driver.prep.common.CM_PER_HARTREE),
                gradient_covariance_error=float(np.max(abs(q.gradient_hartree_per_bohr-t@p.gradient_hartree_per_bohr))),
                Hessian_covariance_error=float(np.max(abs(q.hessian_hartree_per_bohr2-t@p.hessian_hartree_per_bohr2@t.T)))))
        if any(r['gradient_error']>1e-7 or r['Hessian_error']>1e-5 for r in checks):raise ValueError('scalar derivatives failed')
        if any(abs(r['energy_error_cm'])>1e-5 or r['Hessian_covariance_error']>1e-7 for r in rigid):raise ValueError('rigid covariance failed')
        half=folder/'half_step';half.mkdir(exist_ok=True)
        for name in ('original_PES_complete_rates.json','frozen_WL_measure.json','frozen_WL_measure.npz'):
            shutil.copy2(folder/name,half/name)
        return fitted,base,raw,owner,half,source
    original=driver.acquisition.acquire_tiered_anharmonic
    def halved(*args,**kwargs):
        kwargs['steps']*=.5;return original(*args,**kwargs)
    driver.response.build=validated_build;driver.acquisition.acquire_tiered_anharmonic=halved
    try:driver.run()
    finally:driver.response.build=build;driver.acquisition.acquire_tiered_anharmonic=original
    a=json.loads((destination/'complete_rate_comparison.json').read_text())
    b=json.loads((destination/'half_step/complete_rate_comparison.json').read_text())
    change=np.array(b['rates']['native_partition'])/a['rates']['native_partition']-1
    result=dict(case=driver.CASE,scalar_derivative_checks=checks,rigid_covariance_checks=rigid,
        relative_rate_change_on_halving_steps=change.tolist(),maximum_relative_rate_change=float(np.max(abs(change))),
        new_source_observations=0,qualified=bool(np.max(abs(change))<.01))
    (destination/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['qualified']:raise ValueError('rate step convergence failed')
    print('ETHANE_POSITIVE_RESPONSE_VALIDATION',result,flush=True)


if __name__=='__main__':run()
