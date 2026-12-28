"""End-to-end serial/parallel request timing, including worker startup."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':
        raise SystemExit('verified Mac Studio required')
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'packages/matrix-kinetics/src'))
    import numpy as np
    from matrix_kinetics.master_equation import run_request
    from matrix_kinetics.master_equation.states import C_CM_S
    n=1024;energy=(np.arange(n)+.5)*5;counts=(1+energy/100)**2
    crp=lambda rates:(np.asarray(rates)*counts/(5*C_CM_S)).tolist()
    request=dict(schema='matrix.kinetics.master_equation.request.v1',mode='numerical_diagnostic',
        energy_reference='shared zero',temperatures_K=np.linspace(200,1000,48).tolist(),
        pressures_Pa=np.r_[0,np.geomspace(1e-5,1e5,23)].tolist(),
        wells=[dict(well='RC',energy_cm=energy.tolist(),width_cm=[5]*n,
                    log_counts=np.log(counts).tolist(),included_sectors=['SAM','rotation'])],
        capture=dict(well='RC',crp=crp(.02+energy*.0001),
            reactant_log_partition_per_cm3=[40]*48,partition_energy_reference='shared zero'),
        product_channels=[dict(well='RC',name='A',crp=crp(.01+energy*.00002)),
                          dict(well='RC',name='B',crp=crp(.005+energy*.00001))],
        bath_gases=[dict(name='N2',mass_amu=28,mole_fraction=1)],
        well_bath_parameters=dict(RC=dict(N2=dict(well_mass_amu=49,
            collision_diameter_angstrom=4,alpha_300_cm=200,alpha_exponent=.8))))
    rows=[];baseline=None
    for workers in (1,2,4,8,16,24):
        request['execution']=dict(workers=workers,threads_per_worker=1,cpu_budget=24)
        start=time.perf_counter();result=run_request(request);elapsed=time.perf_counter()-start
        values=np.array([[*r['rates_cm3_molecule_s'].values()] for r in result['rows']])
        if baseline is None:
            baseline=values;serial_time=elapsed
        error=float(np.max(abs(values/baseline-1)))
        if error>1e-12:
            raise AssertionError(error)
        row=dict(workers=workers,wall_s=elapsed,speedup=serial_time/elapsed,
            maximum_relative_rate_difference=error,conditions=len(result['rows']))
        rows.append(row);print(json.dumps(row),flush=True)
    report=dict(host=platform.node(),rows=rows,
        implementation_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (root/'packages/matrix-kinetics/src/matrix_kinetics/master_equation').glob('*.py')},states=n,temperatures=48,pressures=24,
        scope='Synthetic two-product pressure grid; complete run_request wall time including spawn, data transfer, assembly, validation and collection. No molecular accuracy claim.',
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (root/'qualification/performance_parallel.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
