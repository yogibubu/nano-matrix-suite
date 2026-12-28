"""Collect completed immutable fit checkpoints and qualification outcomes."""
import argparse
import json
from pathlib import Path
import tarfile
import numpy as np
from two_molecular_reactions import host_identity


def collect(base, output):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    cases = ('h2s_oh','syn_vinyl_alcohol_cn')
    families = {'exppe':base/'bane-pivot-exppe-20261211','double-exponential':base/'bane-pivot-de-20261211'}
    summary = dict(schema='matrix.capture.pivot-fit-evidence.v1',host=host,
        new_qm_points=0,all_controls_unchanged=True,production_field_qualified=False,cases={})
    archive = output.with_suffix('.tar.gz')
    with tarfile.open(archive,'w:gz') as tar:
        for case in cases:
            source=base/'bane-generality-20261210'/case/'with_fixed_radial_scans'
            sourcefile=source/'fit_root_followed/endpoints.npz'
            data=np.load(sourcefile);controls=data['ids'][data['held']].tolist()
            row=dict(source_sha256=sha256_file(sourcefile),training_count=len(data['xyz'])-len(controls),
                     control_count=len(controls),control_ids=controls,families={})
            tar.add(sourcefile,arcname=f'inputs/{case}/endpoints.npz')
            tar.add(base/'bane-generality-20261210'/(case+'.json'),arcname=f'inputs/{case}/case.json')
            for name in ('construction.json','complex.xyzin'):
                tar.add(source/name,arcname=f'inputs/{case}/{name}')
            for family,root in families.items():
                directory=root/case
                launch=json.loads((directory/'launch_request.json').read_text())
                if launch['observations_sha256']!=row['source_sha256'] or launch['control_ids']!=controls:
                    raise ValueError('fit dataset or held-control identities changed')
                parent=directory/'demonstrated_procedure'
                physical=[json.loads((parent/f'physical{i}.json').read_text()) for i in range(2)]
                chosen=min(physical,key=lambda r:r['objective'])
                final=directory/'demonstrated_scan_complete'
                validation=json.loads((final/'validation.json').read_text())
                fit_report=json.loads((parent/'parent_report.json').read_text())
                row['families'][family]=dict(
                    selected_optimizer_converged=chosen['optimizer_converged'],
                    starts=[{k:p[k] for k in ('nfev','objective','optimality','optimizer_converged','parameter_count')} for p in physical],
                    training_cv=fit_report['selected']['training_cv'],
                    validation_energy_max_hartree=validation['validation_E'],
                    validation_gradient_max_au=validation['validation_G'],
                    failed_control_count=len(validation['failed_validation']),
                    sample_accuracy_pass=validation['sample_accuracy_pass'],
                    derivative_checks_pass=validation['derivative_identity_checks_pass'],
                    derivative_checks=validation['derivative_identity_checks'],
                    potential_id=validation['potential_id'],
                    candidate_checks_pass=bool(chosen['optimizer_converged'] and validation['sample_accuracy_pass']
                                               and validation['derivative_identity_checks_pass']))
                for p in (directory/'launch_request.json',parent/'request.json',parent/'parent_report.json',
                          parent/'parent_field.json',parent/'progress.json',final/'model.json',
                          final/'report.json',final/'validation.json',final/'molecular_bindings.json'):
                    tar.add(p,arcname=f'{family}/{case}/{p.relative_to(directory)}')
                for i in range(2):
                    for suffix in ('.json','_field.json','_checkpoint.json'):
                        p=parent/f'physical{i}{suffix}'
                        tar.add(p,arcname=f'{family}/{case}/{p.relative_to(directory)}')
            summary['cases'][case]=row
        verification=base/'bane-pivot-final-verification-20261211'
        for case in cases:
            p=verification/(case+'.json')
            summary['cases'][case]['radial_screen']=json.loads(p.read_text())
            tar.add(p,arcname=f'radial/{case}.json')
        tests=verification/'tests.log'
        tar.add(tests,arcname='tests.log')
        tar.add(verification/'drivers',arcname='implementations/final_verification/drivers')
        for relative in ('matrix_engines/capture_radial_forms.py','matrix_kinetics/capture_radial_prefit.py',
                         'matrix_kinetics/capture_pair_fit.py'):
            tar.add(verification/'runtime/src'/relative,arcname=f'implementations/final_verification/{relative}')
        reference=families['double-exponential']/'reference_regression/pair_residual_scan_monotone/validation.json'
        reference_result=json.loads(reference.read_text())
        if (reference_result['potential_id']!='4114f737f595a61ec747784cc796dbd3a488895d7e8e4599cd1a22f5963026c6'
                or not reference_result['sample_accuracy_pass'] or not reference_result['derivative_identity_checks_pass']):
            raise ValueError('demonstrated reference regression failed')
        summary['reference_regression']=reference_result
        tar.add(reference,arcname='reference_regression.json')
        for family,root in families.items():
            tar.add(root/'drivers',arcname=f'implementations/{family}/drivers')
            for relative in ('matrix_engines/exppe_gaussian.py','matrix_engines/mapped_exppe_gaussian.py',
                'matrix_engines/virtual_sites.py','matrix_kinetics/capture_pair_fit.py','matrix_architect/capture_pair_seed.py'):
                tar.add(root/'runtime/src'/relative,arcname=f'implementations/{family}/{relative}')
    summary['evidence_archive_sha256']=sha256_file(archive)
    atomic_json_write(output,summary,allow_nan=False)
    print(json.dumps(dict(output=str(output),archive=str(archive),all_controls_unchanged=True,
                         production_field_qualified=False)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();collect(a.base,a.output)
