"""Independent Cartesian finite differences of the complete resident scalar."""
import json,socket
import numpy as np
import qualify_native_rigid_invariance as qualification


def run(case):
    model,_,_,rows,_=qualification.build(case);b=qualification.oh.BOHR_TO_ANGSTROM
    checks=[]
    for arc in (-.3,.3):
        xyz=np.asarray(next(r['xyz_A'] for r in rows if r['arc_A_sqrt_amu']==arc))
        p=model(xyz)
        for step in (1e-5,5e-6):
            g=np.zeros(xyz.size);h=np.zeros((xyz.size,xyz.size))
            for i,delta in enumerate(np.eye(xyz.size)*step):
                plus=model(xyz+delta.reshape(xyz.shape));minus=model(xyz-delta.reshape(xyz.shape))
                g[i]=(plus.energy_hartree-minus.energy_hartree)/(2*step)*b
                h[:,i]=(plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*step)*b
            checks.append(dict(arc=arc,step_angstrom=step,
                maximum_gradient_error_hartree_per_bohr=float(np.max(abs(g-p.gradient_hartree_per_bohr))),
                maximum_Hessian_error_hartree_per_bohr2=float(np.max(abs(h-p.hessian_hartree_per_bohr2)))))
    qualified=all(r['maximum_gradient_error_hartree_per_bohr']<1e-7
        and r['maximum_Hessian_error_hartree_per_bohr2']<1e-5 for r in checks)
    folder=qualification.oh.ROOT/'docs/reports/native_rigid_invariance_20261026'/case
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'derivative_validation.json').write_text(json.dumps(dict(case=case,checks=checks,
        qualified=qualified,new_source_observations=0,fitted_scalar_only=True),indent=2)+'\n')
    print('RIGID_SCALAR_CARTESIAN_VALIDATION',case,qualified,checks,flush=True)
    if not qualified:raise ValueError('complete scalar Cartesian derivatives failed')


if __name__=='__main__':
    if socket.gethostname() not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('verified compute host required')
    import sys
    for case in sys.argv[1:] or ['OH_CH4','H_NH3']:run(case)
