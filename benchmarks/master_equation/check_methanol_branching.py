"""Unfitted experimental product fractions from the saved complete master equation.

The common reactant partition normalization cancels exactly from branching;
no absolute rate at a new temperature is inferred from an interpolated measure.
"""
from pathlib import Path
import sys,json,subprocess,hashlib
ROOT=Path(__file__).resolve().parents[2]
for src in (ROOT/'packages').glob('*/src'):sys.path.insert(0,str(src))

def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Verified Mac Studio required')
    from matrix_kinetics.master_equation.xyzin import load_request
    from matrix_kinetics.master_equation.workflow import run_request
    source=ROOT/'docs/reports/chemical_master_equation_20261101/Calibrated_298K/de6.25_E20000_a200.xyzin'
    out=ROOT/'docs/reports/methanol_branching_20261102';out.mkdir(parents=True,exist_ok=True)
    request=load_request(source)
    request['temperatures_K']=[298.,393.];request['pressures_Pa']=[1.e5]
    request['capture']['reactant_log_partition_per_cm3']=[0.,0.]
    request['execution'].update(workers=2,cpu_budget=2,threads_per_worker=1,checkpoint_directory=str(out/'checkpoints'))
    result=run_request(request)
    measured={298.:(.11,.03),393.:(.22,.07)};rows=[]
    for row in result['rows']:
        rates=row['rates_cm3_molecule_s'];fraction=rates['H2O+CH3O']/(rates['H2O+CH2OH']+rates['H2O+CH3O']);T=row['temperature_K']
        rows.append(dict(temperature_K=T,CH3O_fraction=fraction,measured_fraction=measured[T][0],reported_uncertainty=measured[T][1],difference=fraction-measured[T][0],flux_closure=row['flux_closure'],stationary_relative_residual=row['stationary_relative_residual']))
    old=json.loads((source.with_suffix('.json')).read_text());row=next(r for r in old['rows'] if r['temperature_K']==298 and r['pressure_Pa']==1e5);v=row['rates_cm3_molecule_s'];oldfraction=v['H2O+CH3O']/(v['H2O+CH2OH']+v['H2O+CH3O'])
    replay=rows[0]['CH3O_fraction']-oldfraction
    if abs(replay)>1e-10:raise ValueError('Branching normalization cancellation does not reproduce 298 K')
    report=dict(source_doi='10.1002/bbpc.19830871112',experimental_source='Haegele et al. 1983, abstract; uncertainties as reported, no confidence level inferred',rows=rows,calibration_changed=False,absolute_rates_at_new_temperature_reported=False,reactant_normalization='set to unity; common positive injection normalization cancels from product fractions exactly in the linear master equation',replay_298K_fraction_difference=replay,new_PES_or_electronic_points=0,input_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (out/'branching.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
