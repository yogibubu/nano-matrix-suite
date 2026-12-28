"""Independent unmodified TUMME energy-dependent kernel and collision integral."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,subprocess,sys
import numpy as np


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':
        raise SystemExit('verified Mac Studio required')
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'packages/matrix-kinetics/src'));reference=root/'reference/TUMME2023/src';sys.path.insert(0,str(reference))
    import species_lib,collision_lib
    from matrix_kinetics.master_equation import StateMeasure,bath_collision_frequency
    from matrix_kinetics.master_equation.energy_dependent_collisions import EnergyDependentExponentialOperator
    from matrix_kinetics.master_equation.collision_models import lennard_jones_collision_frequency
    from matrix_kinetics.master_equation.states import HC_OVER_KB_CM_K
    rows=[]
    for n in (32,128,512):
        for T in (200.,300.,600.):
            step=10.;ceiling=(n+.5)*step;Tcm=T/HC_OVER_KB_CM_K
            parameters=SimpleNamespace(dE=1.,Tc=300/HC_OVER_KB_CM_K,exponent=.7,slope=.03,EdConst=80.)
            stub=SimpleNamespace(ener_step=step,ener_ref=ceiling,T=Tcm,E0=0.,dos=np.ones(int(ceiling)+10))
            species_lib.Well_class.setKernel(stub,parameters)
            stochastic=stub._Well_class__kernel
            if stochastic.shape!=(n,n):raise AssertionError('native source truncated the declared domain')
            energy=ceiling-np.arange(n)*step
            states=StateMeasure('A',energy,[step]*n,np.log(np.full(n,step)),'zero',('SAM',))
            alpha=(80+.03*energy)*(T/300)**.7
            kernel=EnergyDependentExponentialOperator(states,T,alpha,1.,block_size=32)
            actual=kernel.dense_matrix(maximum_states=512);expected=stochastic-np.eye(n)
            difference=float(np.max(abs(actual-expected)))
            if difference>2e-12:raise AssertionError((n,T,difference))
            rows.append(dict(states=n,temperature_K=T,maximum_matrix_absolute_difference=difference))
    integral=[]
    for reduced in (.3,1.,2.,3.,3.1,10.,100.,300.):
        native=collision_lib.LJ_collision_class(1.,1.,1.,1.,4.,4.)
        native.set_T(reduced);native.set_p(1.);native.setCollisionFrequency()
        T=200*reduced
        parameters=dict(well_mass_amu=49,bath_mass_amu=28,well_sigma_angstrom=4,bath_sigma_angstrom=4,
                        well_epsilon_K=200,bath_epsilon_K=200)
        actual=lennard_jones_collision_frequency(T,1000,.4,**parameters,transport_model='tumme_2023')
        hard=bath_collision_frequency(T,1000,.4,well_mass_amu=49,bath_mass_amu=28,collision_diameter_angstrom=4)
        error=abs(actual/hard/native.omega-1)
        if error>1e-14:raise AssertionError((reduced,error))
        integral.append(dict(reduced_temperature=reduced,relative_omega_difference=float(error)))
    report=dict(reference_doi='10.5281/zenodo.7943284',energy_dependent_rows=rows,collision_integral_rows=integral,
        reference_sha256={name:hashlib.sha256((reference/name).read_bytes()).hexdigest() for name in ('species_lib.py','collision_lib.py')},
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'packages/matrix-kinetics/src/matrix_kinetics/master_equation').glob('*.py')},
        scope='Original native TUMME higher-energy-dependent proposal, recursive normalization and positive constant DOS on identical grids; no domain truncation in these cases. Dimensionless collision integrals compare without changing either source unit system.')
    (root/'qualification/tumme_collision_models.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(kernel_cases=len(rows),max_error=max(r['maximum_matrix_absolute_difference'] for r in rows),integral_cases=len(integral))),flush=True)


if __name__=='__main__':main()
