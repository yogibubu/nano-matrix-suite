"""Independent original MESS low-eigenvalue method against projected elimination."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import numpy as np


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':
        raise SystemExit('verified Mac Studio required')
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'packages/matrix-kinetics/src'))
    sys.path.insert(0,str(Path(__file__).parent))
    from compare_mess import ours,read_constants,rate_table,digest
    from matrix_kinetics.master_equation import low_eigenvalue_reduction
    from scipy.special import logsumexp
    from threadpoolctl import threadpool_limits
    previous=json.loads((root/'qualification/mess.json').read_text())
    constants=read_constants(root/'reference/MESS')
    executable=root/'reference/mess-portable-build/build/mess'
    environment=os.environ.copy();environment.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    records=[]
    with threadpool_limits(limits=1):
        for row in previous['rows']:
            if row['states']>512:
                continue
            wells=row['wells'];n=row['states']//wells;temperature=row['temperature_K'];pressure=row['pressure_bar']
            folder=root/'qualification/mess_cases_canonical'/f'{wells}w_{n}e_{int(temperature)}K_{pressure:g}bar'
            text=(folder/'timed.inp').read_text().replace('CalculationMethod direct',f'CalculationMethod low-eigenvalue\nWithCRM\nChemicalThreshold 0\nDefaultChemicalSize {wells}')
            (folder/'low.inp').write_text(text)
            start=time.perf_counter()
            with (folder/'low.console').open('w') as log:
                subprocess.run([str(executable),'low.inp'],cwd=folder,env=environment,stdout=log,stderr=subprocess.STDOUT,
                               check=True,timeout=180)
            reference_wall=time.perf_counter()-start
            model,direct,T,frequency=ours(wells,n,temperature,pressure,row['energy_reference_cm'],row['energy_step_cm'],constants)
            start=time.perf_counter();zero=low_eigenvalue_reduction(model);zero_wall=time.perf_counter()-start
            first=low_eigenvalue_reduction(model,order=1)
            thermal=temperature*constants['kelv']/constants['incm']
            # Compare the raw zero-frequency approximation even when its full-state
            # residual rejects it as a physical reduced model. Do not override the gate.
            factors=np.exp([logsumexp(b.thermal_log_weights(T))-np.log(f*thermal**2/100)
                            for b,f in zip(model.blocks,(1,2))])
            raw_rates=zero.zero_frequency_rates_s1*factors[None,:]
            raw_products={name:(values@zero.state_embedding)*factors
                          for name,values in model.sink_rates.items()}
            reference=rate_table(folder/'low.out');differences=[]
            for i,block in enumerate(model.blocks):
                ours_row={b.well:raw_rates[j,i] for j,b in enumerate(model.blocks) if i!=j}
                ours_row.update({name:values[i] for name,values in raw_products.items()})
                ours_row[block.well]=-raw_rates[i,i]
                for name,value in ours_row.items():
                    other=reference[block.well][name]
                    if max(abs(value),abs(other))>1e-14:
                        differences.append(abs(value-other)/max(abs(value),abs(other)))
            difference=max(differences)
            if difference>1e-4:
                raise AssertionError((folder.name,difference))
            error0=float(max(abs(zero.eigenvalues_s1-direct.eigenvalues_s1[:wells])))
            error1=float(max(abs(first.eigenvalues_s1-direct.eigenvalues_s1[:wells])))
            records.append(dict(wells=wells,states=wells*n,temperature_K=temperature,pressure_bar=pressure,
                maximum_reference_rate_relative_difference=float(difference),
                zero_frequency_eigenvalue_error_s1=error0,first_moment_eigenvalue_error_s1=error1,
                zero_frequency_qualified=zero.valid,first_moment_qualified=first.valid,
                zero_frequency_modal_residual=zero.eigen_residual,first_moment_modal_residual=first.eigen_residual,
                our_projection_wall_s=zero_wall,reference_complete_wall_s=reference_wall,
                reference_input_sha256=digest(folder/'low.inp')))
            print(json.dumps(records[-1]),flush=True)
    result=dict(reference=previous['reference'],rows=records,
        source_sha256={p.name:digest(p) for p in (root/'packages/matrix-kinetics/src/matrix_kinetics/master_equation').glob('*.py')},
        scope='Independent MESS low-eigenvalue rate tables versus zero-frequency projected elimination with identical physical inputs and canonical well normalization. First resolvent moment is an optional internal extension tested against full chemical eigenmodes. Wall timings include different setup scopes and are not pure solver speedups.')
    (root/'qualification/mess_low_eigenvalue.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
