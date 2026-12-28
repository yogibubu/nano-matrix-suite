"""Archive radial-first fits with their unchanged-control qualifications."""
import argparse,json,tarfile
from pathlib import Path
from two_molecular_reactions import host_identity


def collect(base,output):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    cases=('h2s_oh','syn_vinyl_alcohol_cn')
    direct=base/'bane-radial-first-20261211'
    linear=base/'bane-radial-linear-20261211'
    checked=base/'bane-radial-linear-checkpointed-20261211'
    summary=dict(schema='matrix.capture.radial-first-evidence.v1',host=host,
        new_qm_points=0,controls_unchanged=True,production_field_qualified=False,cases={})
    with tarfile.open(output.with_suffix('.tar.gz'),'w:gz') as archive:
        for case in cases:
            row={}
            for kind,root in (('exppe',direct/case),('exp-4-6',(linear if case=='h2s_oh' else checked)/case/'completed')):
                final=root/'final_scan_complete'
                validation=json.loads((final/'validation.json').read_text())
                radial=json.loads((root/'radial_stage.json').read_text())
                row[kind]=dict(radial_stage=radial,
                    validation={k:validation[k] for k in ('potential_id','validation_E','validation_G',
                        'training_E','training_G','failed_validation','sample_accuracy_pass',
                        'derivative_identity_checks','derivative_identity_checks_pass')})
                for relative in ('physical_parent.json','radial_stage.json','radial_baseline/model.json',
                    'radial_baseline/request.json','radial_baseline/report.json',
                    'demonstrated_procedure/request.json','demonstrated_procedure/progress.json',
                    'demonstrated_procedure/parent_report.json','demonstrated_procedure/parent_field.json',
                    'final_scan_complete/model.json','final_scan_complete/validation.json',
                    'final_scan_complete/report.json','final_scan_complete/predictions.npz'):
                    archive.add(root/relative,arcname=f'{case}/{kind}/{relative}')
                if kind=='exp-4-6':
                    physical=root.parent/'linear_physical_fit.json'
                    row[kind]['linear_fit']=json.loads(physical.read_text())
                    archive.add(physical,arcname=f'{case}/{kind}/linear_physical_fit.json')
                    checkpoint=root.parent/'linear_checkpoint.json'
                    if checkpoint.exists():archive.add(checkpoint,arcname=f'{case}/{kind}/linear_checkpoint.json')
            audit=checked/(case+'_data_audit.json')
            row['geometry_audit']=json.loads(audit.read_text())
            ids=row['geometry_audit']['control_ids']
            for kind in ('exppe','exp-4-6'):
                if row[kind]['radial_stage']['original_control_ids']!=ids:raise ValueError('control identities changed')
            summary['cases'][case]=row
            archive.add(audit,arcname=f'{case}/data_audit.json')
        reference=linear/'reference_regression/pair_residual_scan_monotone/validation.json'
        summary['reference_regression']=json.loads(reference.read_text())
        archive.add(reference,arcname='reference_regression.json')
        archive.add(checked/'tests.log',arcname='tests.log')
        for name,run in (('radial_first',direct),('radial_linear',linear),('radial_linear_checkpointed',checked)):
            archive.add(run/'drivers',arcname=f'implementation/{name}/drivers')
            for relative in ('matrix_engines/exppe_gaussian.py','matrix_kinetics/capture_pair_field.py'):
                archive.add(run/'runtime/src'/relative,arcname=f'implementation/{name}/{relative}')
        archive.add(checked/'runtime/src/matrix_kinetics/capture_radial_linear.py',arcname='implementation/capture_radial_linear.py')
        archive.add(checked/'final_verification_code',arcname='implementation/final_verification_code')
    summary['archive_sha256']=sha256_file(output.with_suffix('.tar.gz'))
    atomic_json_write(output,summary,allow_nan=False)
    print(json.dumps(dict(output=str(output),controls_unchanged=True,production_field_qualified=False)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();collect(a.base,a.output)
