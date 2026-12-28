"""Collect gate-filtered Gram selection and unchanged-control results."""
import argparse,json,tarfile
from pathlib import Path
from two_molecular_reactions import host_identity


def collect(root,output):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    result=dict(schema='matrix.capture.gram-admissible-evidence.v1',host=host,
        new_qm_points=0,controls_unchanged=True,production_field_qualified=False,cases={})
    with tarfile.open(output.with_suffix('.tar.gz'),'w:gz') as archive:
        for case in ('h2s_oh','syn_vinyl_alcohol_cn'):
            directory=root/case
            names=dict(selection='selection.json',training_replay='training_replay.json',
                final_validation='final_scan_complete/validation.json',
                support_diagnostic='support_diagnostic.json',request='comparison_request.json')
            row={k:json.loads((directory/v).read_text()) for k,v in names.items()}
            if not row['training_replay']['training_pass'] or len(row['request']['control_ids'])!=32:
                raise ValueError('training qualification or control identities changed')
            if row['selection']['independent_controls_used_for_selection']:
                raise ValueError('excluded targets entered selection')
            result['cases'][case]=row
            for relative in tuple(names.values())+('selected_parent_field.json','radial_angular/candidate_field.json',
                'final_scan_complete/model.json','final_scan_complete/report.json','final_scan_complete/predictions.npz',
                'original_validation_view/independent_capture/qm_observations.npz'):
                archive.add(directory/relative,arcname=f'{case}/{relative}')
        reference=root/'reference_regression/pair_residual_scan_monotone/validation.json'
        result['reference_regression']=json.loads(reference.read_text())
        archive.add(reference,arcname='reference_regression.json')
        archive.add(root/'drivers',arcname='implementation/drivers')
        archive.add(root/'tests',arcname='implementation/tests')
        archive.add(root/'tests.log',arcname='tests.log')
        for relative in ('matrix_kinetics/capture_pair_fit.py','matrix_kinetics/capture_pes.py',
            'matrix_kinetics/capture_pair_field.py','matrix_kinetics/capture_scan_patch.py',
            'matrix_engines/exppe_gaussian.py','matrix_engines/mapped_exppe_gaussian.py','matrix_engines/virtual_sites.py'):
            archive.add(root/'runtime/src'/relative,arcname=f'implementation/{relative}')
    result['evidence_archive_sha256']=sha256_file(output.with_suffix('.tar.gz'))
    atomic_json_write(output,result,allow_nan=False)
    print(json.dumps(dict(output=str(output),controls_unchanged=True,production_field_qualified=False)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();collect(a.root,a.output)
