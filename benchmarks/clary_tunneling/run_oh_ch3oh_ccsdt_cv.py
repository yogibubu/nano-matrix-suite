"""Finite CCSD(T) core correlation correction on preserved revDSD geometries.

Uses the existing Molpro launch/authorization owners. Six energy calculations,
one at a time, on Mac Studio only; completed results are never recomputed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import socket
import subprocess

from run_ccsdtq_correction import geometry_from_molpro


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def run(source):
    name = subprocess.run(['scutil', '--get', 'ComputerName'],
                          capture_output=True, text=True, check=True).stdout.strip()
    if name != 'Mac Studio di Vincenzo':
        raise RuntimeError('Verified Mac Studio required')
    from matrix_core import CalculationResources, authorize_calculation_launch
    from matrix_engines import prepare_external_qm_launch_plan
    from matrix_molpro import MOLPRO_SPEC, run_molpro_job
    source = source.resolve()
    root = source/'ccsdt_cv_20261104'
    root.mkdir(exist_ok=True)
    sources = {case: source/'geometry'/f'{case}.molpro'
               for case in ('OH', 'methanol', 'TS')}
    plan = dict(method='CCSD(T)', orbital_reference='UHF for OH/TS; RHF for methanol',
                basis='cc-pwCVTZ on C/O; cc-pVTZ on H',
                correction='[E_AE-E_FC](TS)-[E_AE-E_FC](OH)-[E_AE-E_FC](methanol)',
                geometry='preserved revDSD-PBEP86-D3(BJ)/jun-cc-pVTZ',
                source_sha256={k: hashlib.sha256(v.read_bytes()).hexdigest()
                               for k,v in sources.items()},
                host=socket.getfqdn(), maximum_jobs=6, concurrent_jobs=1,
                processes_per_job=4, memory_GB_per_job=16,
                CBS_included=False, ZPE_included=False,
                authorization='User: per il CV fai CCSD(T)/cc-pWCTZ')
    plan_path = root/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('Existing CV acquisition identity changed')
    save(plan_path, plan)
    values = {}
    for case, original in sources.items():
        rows = geometry_from_molpro(original.read_text())
        symbols = [row.split()[0].upper() for row in rows]
        if any(s not in ('H','C','O') for s in symbols):
            raise ValueError('This molecular acquisition is scoped to H/C/O')
        frozen = sum(s != 'H' for s in symbols)
        spin = 0 if case == 'methanol' else 1
        reference, method = ('rhf','ccsd(t)') if spin == 0 else ('uhf','uccsd(t)')
        label = 'CCSD(T)' if spin == 0 else 'UHF-UCCSD(T)'
        values[case] = {}
        for variant, core in (('FC', frozen), ('AE', 0)):
            folder = root/case/variant
            folder.mkdir(parents=True, exist_ok=True)
            text = ('***,Fixed-geometry CCSD(T) core correlation\n'
                    'memory,500,m\nfile,2,cv.wfu\nsymmetry,nosym\nangstrom\n'
                    'geometry={\n'+'\n'.join(rows)+'\n}\n'
                    f'charge=0\nspin={spin}\n'
                    'basis={\ndefault=cc-pwCVTZ\nH=cc-pVTZ\n}\n'
                    f'{reference}\n{{{method};core,{core}}}\n')
            signature = hashlib.sha256(text.encode()).hexdigest()
            inp, record = folder/'molpro.com', folder/'result.json'
            if inp.exists() and inp.read_text() != text:
                raise ValueError('Preserved CV input changed')
            if record.exists():
                result = json.loads(record.read_text())
                if result['input_sha256'] != signature:
                    raise ValueError('Completed CV input identity mismatch')
            else:
                # A prior attempt must be inspected and resumed explicitly.
                cached_output = folder/'molpro.out'
                completed_output = (cached_output.exists() and
                    'Molpro calculation terminated' in cached_output.read_text() and
                    'ERROR EXIT' not in cached_output.read_text())
                if inp.exists() and not completed_output:
                    raise RuntimeError(f'Unfinished calculation preserved: {folder}')
                inp.write_text(text)
                resources = CalculationResources(process_count=4, threads_per_process=1,
                    memory_per_job_gb=16, concurrent_jobs=1)
                env = dict(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
                executable = '/usr/local/molpro/molpro_2025.4/bin/molpro'
                launch = prepare_external_qm_launch_plan(folder, MOLPRO_SPEC,
                    executable=executable, input_path=inp, extra_args=('-n','4'),
                    resources=resources, env=env)
                authorization = authorize_calculation_launch(launch,
                    approved_plan_sha256=launch.sha256,
                    authorized_by=plan['authorization'])
                save(root/'status.json', dict(stage='running', case=case,
                    variant=variant, completed=values))
                print('START', case, variant, flush=True)
                if completed_output:
                    output = cached_output
                else:
                    answer = run_molpro_job(folder, executable=executable, input_path=inp,
                        extra_args=('-n','4'), resources=resources, env=env,
                        launch_authorization=authorization, timeout=172800, timeout_retries=0)
                    if answer.success is not True:
                        raise RuntimeError(answer.message)
                    output = Path(answer.output_path)
                matches = re.findall(r'!'+re.escape(label)+r'\s+(?:total\s+)?energy\s+(-?\d+\.\d+)',
                                     output.read_text(), flags=re.I)
                if not matches:
                    raise ValueError('Reference-specific CCSD(T) final energy missing')
                result = dict(energy_hartree=float(matches[-1]), input_sha256=signature,
                    output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                    output=str(output), frozen_core_orbitals=core,
                    orbital_reference=reference, method=method)
                save(record, result)
            values[case][variant] = result['energy_hartree']
            print('DONE', case, variant, values[case][variant], flush=True)
    increments = {case: (v['AE']-v['FC'])*2625.4996394799
                  for case,v in values.items()}
    delta = increments['TS']-increments['OH']-increments['methanol']
    result = dict(stage='completed', energies_hartree=values,
                  correlation_increments_kj_mol=increments,
                  barrier_CV_correction_kj_mol=delta,
                  baseline_without_CBS_CV_ZPE_kj_mol=6.928940188072714,
                  barrier_with_CV_without_CBS_ZPE_kj_mol=6.928940188072714+delta)
    save(root/'comparison.json', result)
    save(root/'status.json', result)
    print('CV CORRECTION kJ/mol', delta, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    run(parser.parse_args().source)
