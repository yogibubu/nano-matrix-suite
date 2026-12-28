"""Collect the approved native Gram comparison and training-only audit."""
import argparse,json,tarfile
from pathlib import Path
from two_molecular_reactions import host_identity


def collect(root,output):
    host=host_identity()
    from matrix_core import atomic_json_write,sha256_file
    result=dict(schema='matrix.capture.radial-gram-comparison-evidence.v1',host=host,
        new_qm_points=0,controls_unchanged=True,production_field_qualified=False,cases={})
    with tarfile.open(output.with_suffix('.tar.gz'),'w:gz') as archive:
        for case in ('h2s_oh','syn_vinyl_alcohol_cn'):
            directory=root/case
            native=json.loads((directory/'radial_angular/validation.json').read_text())
            final=json.loads((directory/'final_scan_complete/validation.json').read_text())
            audit=json.loads((directory/'radial_angular/training_audit/summary.json').read_text())
            request=json.loads((directory/'comparison_request.json').read_text())
            native_request=json.loads((directory/'radial_angular/request.json').read_text())
            if request['control_ids']!=native_request['control_ids'] or len(request['control_ids'])!=32:
                raise ValueError('control identities changed')
            result['cases'][case]=dict(request=request,native_selection=native,
                final_validation=final,training_audit=audit)
            for relative in ('comparison_request.json','radial_angular/request.json','radial_angular/validation.json',
                'radial_angular/candidate_field.json','radial_angular/training.npz',
                'radial_angular/training_audit/request.json','radial_angular/training_audit/summary.json',
                'final_scan_complete/model.json','final_scan_complete/validation.json',
                'final_scan_complete/report.json','final_scan_complete/predictions.npz'):
                archive.add(directory/relative,arcname=f'{case}/{relative}')
            for path in (directory/'radial_angular').glob('r*_a*_b*_m*.json'):
                archive.add(path,arcname=f'{case}/radial_angular/{path.name}')
        reference=root/'reference_regression/pair_residual_scan_monotone/validation.json'
        result['reference_regression']=json.loads(reference.read_text())
        if (result['reference_regression']['potential_id']!='4114f737f595a61ec747784cc796dbd3a488895d7e8e4599cd1a22f5963026c6'
                or not result['reference_regression']['sample_accuracy_pass']):
            raise ValueError('demonstrated reference regression failed')
        archive.add(reference,arcname='reference_regression.json')
        archive.add(root/'drivers',arcname='implementation/drivers')
        archive.add(root/'tests',arcname='implementation/tests')
        archive.add(root/'tests.log',arcname='tests.log')
        for relative in ('matrix_kinetics/capture_pes.py','matrix_kinetics/capture_pair_field.py',
                         'matrix_kinetics/capture_scan_patch.py','matrix_engines/exppe_gaussian.py',
                         'matrix_engines/mapped_exppe_gaussian.py','matrix_engines/virtual_sites.py'):
            archive.add(root/'runtime/src'/relative,arcname=f'implementation/{relative}')
    result['evidence_archive_sha256']=sha256_file(output.with_suffix('.tar.gz'))
    atomic_json_write(output,result,allow_nan=False)
    print(json.dumps(dict(output=str(output),controls_unchanged=True,production_field_qualified=False)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();collect(a.root,a.output)
