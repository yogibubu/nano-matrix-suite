"""Interleave native and ESD timing from approved immutable physical inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
from matrix_core.process_timing import time_process


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def cases(specifications):
    pairs = [value.split('=', 1) for value in specifications]
    result = {name: Path(path).resolve() for name, path in pairs}
    if len(result) != len(pairs) or any(Path(name).name != name or name in ('.', '..') for name in result):
        raise ValueError('Unique simple case names required')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-input', nargs='+', required=True, metavar='CASE=PATH')
    p.add_argument('--esd-input', nargs='+', required=True, metavar='CASE=PATH')
    p.add_argument('--dependency', nargs='+', type=Path, required=True)
    p.add_argument('--native', type=Path, required=True)
    p.add_argument('--orca', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--expected-host', required=True)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--external-module', action='store_true',
                   help='Execute orca_esd directly from captured .esdinp.tmp and restart dependencies')
    a = p.parse_args()
    if socket.getfqdn() != a.expected_host:
        raise RuntimeError('Compute host identity mismatch')
    native, external = cases(a.native_input), cases(a.esd_input)
    if native.keys() != external.keys() or a.repeats < 3:
        raise ValueError('Matching named physical cases and at least three repetitions required')
    executables = dict(native=a.native.resolve(), ESD=a.orca.resolve())
    dependency_hashes = {str(f.resolve()): digest(f) for f in a.dependency}
    if len({f.name for f in a.dependency}) != len(a.dependency):
        raise ValueError('Distinct dependency basenames required')
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    records = []
    for repeat in range(a.repeats):
        for name in (list(native) if repeat % 2 == 0 else list(reversed(native))):
            for program in (('native', 'ESD') if repeat % 2 == 0 else ('ESD', 'native')):
                folder = a.output.resolve()/name/f'{program}-{repeat+1}'
                folder.mkdir(parents=True, exist_ok=True)
                source = native[name] if program == 'native' else external[name]
                identity = dict(input_sha256=digest(source), executable_sha256=digest(executables[program]),
                                dependency_sha256=dependency_hashes)
                target = folder/'timing.json'
                if target.exists():
                    row = json.loads(target.read_text())
                    if row['identity'] != identity:
                        raise ValueError('Existing result identity differs; use a new campaign directory')
                    records.append(row)
                    continue
                if program == 'native':
                    command = [str(executables[program]), str(source), str(folder/'result')]
                else:
                    for f in (source, *a.dependency):
                        shutil.copy2(f, folder/f.name)
                    command = [str(executables[program]), source.name]
                    if a.external_module:
                        suffix='.esdinp.tmp'
                        if not source.name.endswith(suffix):
                            raise ValueError('Captured .esdinp.tmp input required for direct ESD execution')
                        command += [source.name[:-len(suffix)], str(folder)]
                with (folder/'console.txt').open('w') as log:
                    measurement = time_process(command, cwd=folder, env=env, stdout=log, timeout_seconds=180)
                row = dict(case=name, program=program, repeat=repeat+1, identity=identity,
                           wall_seconds=measurement.wall_seconds, load_average=os.getloadavg())
                if program == 'native':
                    result = json.loads((folder/'result-result.json').read_text())
                    row['internal_seconds'] = result.get('seconds_including_input_and_spectral_export',result.get('seconds'))
                    row['strength_recovery'] = (result['fraction'] if 'fraction' in result else
                        result['captured_bank_norm']/result['bank_norm_sum_rule'])
                else:
                    text = (folder/'console.txt').read_text()
                    if 'ORCA ESD FINISHED WITHOUT ERROR' not in text:
                        raise ValueError('External calculation did not complete')
                    match = re.search(r'Total run time:\s*(\d+) days (\d+) hours (\d+) minutes (\d+) seconds', text)
                    if match:
                        days, hours, minutes, seconds = map(int, match.groups())
                        row['internal_seconds_rounded'] = 86400*days+3600*hours+60*minutes+seconds
                    row['new_electronic_model_data'] = False
                target.write_text(json.dumps(row, indent=2)+'\n')
                records.append(row)
                print(name, program, repeat+1, measurement.wall_seconds, flush=True)
    from statistics import median
    summary = {}
    for name in native:
        summary[name] = {program: dict(median_seconds=median(r['wall_seconds'] for r in records
                            if r['case']==name and r['program']==program),
                            samples=[r for r in records if r['case']==name and r['program']==program])
                         for program in executables}
        summary[name]['whole_process_speed_ratio'] = summary[name]['ESD']['median_seconds']/summary[name]['native']['median_seconds']
    report = dict(host=socket.getfqdn(), threads=1, repetitions=a.repeats,
                  native_executable_sha256=digest(a.native), orca_executable_sha256=digest(a.orca),
                  cases=summary, external_module=a.external_module,
                  scope='Whole executable process from identical precomputed Cartesian fields; direct ESD module and full ORCA workflow are distinguished explicitly. No claim of uniform advantage over untested systems.')
    (a.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
