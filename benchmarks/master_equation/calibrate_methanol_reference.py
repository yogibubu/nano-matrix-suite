"""Fit one additional common barrier offset to the 298 K total coefficient.

Each trial reuses the acquired fields and frozen statistical measures and
recomputes the two transmissions, 512 torsional pairs and Ar master equation.
No electronic evaluator or angular acquisition is available here.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

DRIVERS = (
    'prepare_stanton_adjusted_OH.py', 'complete_CH_microcanonical.py',
    'collect_complete_CH_microcanonical.py', 'complete_pressure_rates.py',
)
PRIVATE_OUTPUTS = {'CH_stanton_adjusted', 'Stanton_adjusted_pressure'}


def checked_host():
    host = subprocess.check_output(['scutil', '--get', 'ComputerName'], text=True).strip()
    if host != 'Mac Studio di Vincenzo':
        raise RuntimeError('verified Mac Studio required')
    return host


def link_children(source, destination, *, exclude=()):
    destination.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if item.name in exclude:
            continue
        target = destination/item.name
        if target.is_symlink():
            if target.resolve() != item.resolve():
                raise ValueError('preserved trial input points to a different source: '+str(target))
        elif target.exists():
            raise ValueError('trial input would overwrite a private file: '+str(target))
        else:
            target.symlink_to(item, target_is_directory=item.is_dir())


def prepare_trial(root, extra):
    """Make private output branches; all acquired numerical inputs are reused."""
    label = 'extra_'+format(extra, '.9f').replace('.', 'p')
    trial = root/'calibration_298K'/label
    trial.mkdir(parents=True, exist_ok=True)
    for name in ('packages',):
        target = trial/name
        if not target.exists():
            target.symlink_to(root/name, target_is_directory=True)
    molecular = trial/'molecular'
    link_children(root/'molecular', molecular, exclude=('complete_rates_input', 'output'))
    job = molecular/'complete_rates_input'
    original = root/'molecular/complete_rates_input'
    link_children(original, job, exclude=('output',))
    link_children(original/'output', job/'output', exclude=('rate_assembly',))
    rate = job/'output/rate_assembly'; oldrate = original/'output/rate_assembly'
    link_children(oldrate, rate, exclude=('R2',))
    link_children(oldrate/'R2', rate/'R2', exclude=('IRC_transverse',))
    link_children(oldrate/'R2/IRC_transverse', rate/'R2/IRC_transverse', exclude=('Stanton_adjusted',))
    output = molecular/'output'
    link_children(root/'molecular/output', output, exclude=('master_equation',))
    link_children(root/'molecular/output/master_equation', output/'master_equation', exclude=PRIVATE_OUTPUTS)
    drivers = trial/'benchmarks/master_equation'
    drivers.mkdir(parents=True, exist_ok=True)
    for name in DRIVERS:
        source = root/'benchmarks/master_equation'/name
        target = drivers/name
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError('preserved trial driver differs: '+name)
        if not target.exists():
            shutil.copy2(source, target)
    source = root/'benchmarks/master_equation/molecular_barrier_controls.py'
    text = source.read_text()
    for token in ('empirical_increase_kj_mol=1.55,', 'sum(values.values()) + 1.55'):
        if text.count(token) != 1:
            raise ValueError('unexpected reference-owner source; no trial mutation applied')
    text = text.replace('empirical_increase_kj_mol=1.55,',
        'empirical_increase_kj_mol=1.55 + '+repr(extra)+',\n        original_Stanton_increase_kj_mol=1.55,\n        additional_common_calibration_kj_mol='+repr(extra)+',')
    text = text.replace('sum(values.values()) + 1.55',
                        'sum(values.values()) + 1.55 + '+repr(extra))
    target = drivers/'molecular_barrier_controls.py'
    if target.exists() and target.read_text() != text:
        raise ValueError('preserved trial barrier offset differs')
    if not target.exists():
        target.write_text(text)
    return trial


def execute(trial, driver, arguments=()):
    checked_host()
    logs = trial/'calibration_logs'; logs.mkdir(exist_ok=True)
    label = driver.removesuffix('.py')+'_'+'_'.join(str(a).replace('-', '') for a in arguments)
    log = logs/(label+'.log')
    env = dict(os.environ, MATRIX_ME_RUN_ROOT=str(trial), OPENBLAS_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1', OMP_NUM_THREADS='1')
    with log.open('a') as handle:
        subprocess.run([sys.executable, str(trial/'benchmarks/master_equation'/driver), *arguments],
                       cwd=trial, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)


def trial_result(root, extra):
    trial = prepare_trial(root, extra)
    output = trial/'molecular/output/master_equation/Stanton_adjusted_pressure/de6.25_E20000_a200.json'
    identity = hashlib.sha256(b''.join(
        (trial/'benchmarks/master_equation'/name).read_bytes()
        for name in (*DRIVERS, 'molecular_barrier_controls.py')
    )).hexdigest()
    journal = trial/'calibration_result.json'
    if journal.exists():
        saved = json.loads(journal.read_text())
        if saved['driver_sha256'] != identity:
            raise ValueError('preserved calibration driver identity changed')
        print('REUSED_TRIAL', extra, saved['rate_298K_cm3_molecule_s'], flush=True)
        return saved
    print('TRIAL_BEGIN extra_kj_mol', extra, flush=True)
    # At most four numerical workers, on this single verified host.
    oh = trial/'molecular/complete_rates_input/output/rate_assembly/R2/IRC_transverse/Stanton_adjusted/rates_dx8_de2.5.json'
    if not oh.exists():
        execute(trial, 'prepare_stanton_adjusted_OH.py', ['--prepare-oh'])
    # The common baseline table has a single writer; later parts read its cache.
    execute(trial, 'complete_CH_microcanonical.py', ['--stanton-adjusted', '--shard', '0'])
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(execute, trial, 'complete_CH_microcanonical.py',
                               ['--stanton-adjusted', '--shard', str(i)]) for i in range(1,4)]
        for future in futures:
            future.result()
    collected = trial/'molecular/output/master_equation/CH_stanton_adjusted'
    if not (collected/'complete_flux.npz').exists() or not (collected/'qualification.json').exists():
        execute(trial, 'collect_complete_CH_microcanonical.py', ['--stanton-adjusted'])
    if not output.exists():
        execute(trial, 'complete_pressure_rates.py', ['--stanton-adjusted', '--step', '6.25'])
    result = json.loads(output.read_text())
    row = next(r for r in result['rows'] if r['temperature_K']==298 and r['pressure_Pa']==1e5)
    products = {key: row['rates_cm3_molecule_s'][key] for key in ('H2O+CH2OH','H2O+CH3O')}
    saved = dict(additional_common_shift_kj_mol=extra, rate_298K_cm3_molecule_s=sum(products.values()),
                 products_298K_cm3_molecule_s=products, trial_root=str(trial),
                 driver_sha256=identity, result_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    temporary = journal.with_suffix('.tmp'); temporary.write_text(json.dumps(saved, indent=2)+'\n'); temporary.replace(journal)
    print('TRIAL_COMPLETE', json.dumps(saved), flush=True)
    return saved


def main():
    checked_host()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-extra', type=float, default=.17)
    parser.add_argument('--maximum-trials', type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.maximum_trials <= 3 or not 0 < args.first_extra <= .4:
        raise ValueError('finite calibration: at most three trials, offset in (0, 0.4] kJ/mol')
    import math
    root = Path(os.environ['MATRIX_ME_RUN_ROOT']).resolve()
    base_result = root/'molecular/output/master_equation/Stanton_adjusted_pressure/de6.25_E20000_a200.json'
    base = json.loads(base_result.read_text())
    row = next(r for r in base['rows'] if r['temperature_K']==298 and r['pressure_Pa']==1e5)
    baseline = sum(row['rates_cm3_molecule_s'][name] for name in ('H2O+CH2OH','H2O+CH3O'))
    target = .95e-12; tolerance = 5e-4
    points = [(0., math.log(baseline/target))]; records = []
    extra = args.first_extra
    for attempt in range(args.maximum_trials):
        extra = round(extra, 9)
        saved = trial_result(root, extra); records.append(saved)
        error = math.log(saved['rate_298K_cm3_molecule_s']/target)
        points.append((extra, error))
        if abs(math.expm1(error)) <= tolerance:
            break
        x0, f0 = points[-2]; x1, f1 = points[-1]
        if f1 == f0:
            raise ValueError('barrier calibration has no resolved sensitivity')
        extra = x1 - f1*(x1-x0)/(f1-f0)
        if not 0 < extra <= .4:
            raise ValueError('calibration leaves the finite allowed interval')
    selected = records[-1]
    relative = selected['rate_298K_cm3_molecule_s']/target-1
    result = dict(target_temperature_K=298., target_pressure_bar=1., bath='Ar',
                  target_cm3_molecule_s=target, baseline_cm3_molecule_s=baseline,
                  relative_tolerance=tolerance, attained_relative_difference=relative,
                  converged=abs(relative)<=tolerance, selected=selected, trials=records,
                  interpretation='one-parameter empirical calibration at 298 K; this point is not an independent accuracy test',
                  no_new_electronic_or_angular_points=True)
    targetfile = root/'calibration_298K/calibration.json'
    targetfile.write_text(json.dumps(result, indent=2)+'\n')
    print('CALIBRATION_COMPLETE', json.dumps(result), flush=True)
    if not result['converged']:
        raise RuntimeError('finite calibration budget exhausted; attained result saved')


if __name__ == '__main__':
    main()
