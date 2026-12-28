"""Scientific quadrature and continuation audit before the parent solve."""
from pathlib import Path
import json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.weighted_angular_galerkin import finite_gaussian_axis,pruned_gaussian_fourier_quadrature
from matrix_dvr.energy_continuation import LowerEnergyContinuation


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote scientific audit only')
    axis=finite_gaussian_axis(np.pi/2,.3,5,9)
    independent=finite_gaussian_axis(np.pi/2,.3,5,9,moment_order=512)
    basis=pruned_gaussian_fourier_quadrature([np.pi/2]*3,[.3]*3,4,[9]*3,3,17)
    u,p=basis['values'],basis['momenta'];kinetic=.5*sum(p[:,i].conj().T@p[:,i] for i in range(4))
    energy=np.array([-1000.,-100.,-70.,-50.1,-50.,-40.,0.,500.]);maps=[]
    for floor in (-70.,-100.):
        model=LowerEnergyContinuation(-50.,floor);value,first,second=model.evaluate(energy);errors=[]
        for h in (1e-3,5e-4):
            plus=model.evaluate(energy+h);minus=model.evaluate(energy-h)
            errors.append(dict(step=h,first=float(np.max(abs((plus[0]-minus[0])/(2*h)-first))),
                second=float(np.max(abs((plus[1]-minus[1])/(2*h)-second)))))
        maps.append(dict(lower_limit_cm=floor,minimum=float(value.min()),identity_above_join_error=float(np.max(abs(value[energy>=-50]-energy[energy>=-50]))),
            finite_derivative_errors=errors))
    report=dict(schema='matrix.benchmark.weighted_angular_basis_audit.v1',new_QM=0,
        physical_bounds_degrees=[[-90,90]]*3+[[-180,180]],primitive_basis_count=u.shape[1],quadrature_node_count=len(u),
        orthogonality_error=basis['orthogonality_error'],minimum_free_weak_kinetic_eigenvalue=float(np.linalg.eigvalsh(kinetic).min()),
        kinetic_hermiticity_error=float(np.max(abs(kinetic-kinetic.conj().T))),
        independent_moment_rule_node_error=float(np.max(abs(axis['points']-independent['points']))),
        independent_moment_rule_weight_error=float(np.max(abs(axis['measure_weights']-independent['measure_weights']))),
        energy_continuations=maps,nuclear_spectral_convergence_not_claimed=True)
    if report['orthogonality_error']>1e-9 or report['minimum_free_weak_kinetic_eigenvalue']<=0:raise ValueError('Angular basis preflight failed')
    (ROOT/'global_angular_chart/weighted_angular_basis_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
