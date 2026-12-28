"""Independent complete quadratic GF check of the local adiabatic limit."""
import socket
import numpy as np
from scipy.linalg import eigh
from matrix_dvr.msr import KINETIC_CM_AMU_A2
from matrix_trinity.periodic_sam_relaxation import build_periodic_sam_relaxation
from recalculate_ethane_local_torsion_rates import ROOT,save


def run():
    if socket.gethostname() not in {'Mac.homenet.telecomitalia.it','oracle.sns.it'}:
        raise RuntimeError('verified Mac Studio or Oracle required')
    folder=ROOT/'docs/reports/ethane_adiabatic_lam_sam_20261027';rows=[]
    for path in sorted(folder.glob('local_mixed_[+-]*.npz')):
        d=np.load(path);k=d['stiffness_cm'];g=d['mixed_force_cm'];cross=d['mixed_mass_metric']
        inertia=float(d['local_inertia_amu_A2']);curvature=float(d['angular_curvature_cm_rad2'])
        n=len(g);force=np.block([[np.array([[curvature]]),g[None,:]],[g[:,None],k]])
        metric=np.block([[np.array([[inertia]]),cross[None,:]],[cross[:,None],np.eye(n)]])
        eigen,v=eigh(force,metric);rotor=int(np.argmax(abs(v[0])))
        if np.any(eigen<=0):raise ValueError('complete transverse quadratic reference is not positive')
        exact=float(np.sqrt(2*KINETIC_CM_AMU_A2*eigen[rotor]))
        values={}
        for label,tol in [('selected',10.),('all',1e-10)]:
            r=build_periodic_sam_relaxation(k,g,periodicity=3,reference_inertia_amu_A2=inertia,
                mixed_mass_metric=cross,energy_tolerance_cm=tol,
                relative_inertia_tolerance=.01 if label=='selected' else 1e-10)
            f=curvature-18*r.energy_amplitude_cm
            mass=inertia+float(r.inertia_correction_amu_A2(0.))
            omega=float(np.sqrt(2*KINETIC_CM_AMU_A2*f/mass))
            values[label]=dict(frequency_cm=omega,relative_error=omega/exact-1,
                selected_SAM_count=len(r.selected_indices))
        rows.append(dict(arc_A_sqrt_amu=float(path.stem.removeprefix('local_mixed_')),
            exact_quadratic_rotor_frequency_cm=exact,exact_mode_index=rotor,
            adiabatic=values))
    save(folder/'harmonic_limit_validation.json',dict(points=rows,
        reference='independent full generalized eigenproblem of acquired local quadratic force and mass matrices',
        compute_host=socket.gethostname(),source_PES_calls=0,
        scope='local harmonic adiabatic approximation, not finite-angle PES validation'))
    print('HARMONIC_LIMIT_MAX_RELATIVE_ERROR',max(abs(r['adiabatic']['all']['relative_error']) for r in rows),flush=True)


if __name__=='__main__':run()
