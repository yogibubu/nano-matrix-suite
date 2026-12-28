"""Read-only validation of archived SCF outputs; no electronic calculations."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HA_KCAL = 627.5094740631


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('repository', type=Path)
    args = parser.parse_args()
    root = args.repository.resolve()
    docs = root / 'docs/research/mr_pbe'
    code = root / 'examples/indole_mcpdft/monodeterminant_pilot'
    verified = []
    for folder, count in [('monodeterminant_pilot', 7), ('g2_1_jun', 55), ('g2_1_3f12', 42)]:
        base = docs / folder
        report = json.loads((base / 'result.json').read_text())
        request = report['request']
        source = base / 'executed_run_g2_subset.py'
        assert sha(source) == request['driver_sha256']
        assert sha(code / 'spin_pbe_scf.py') == request['functional_sha256']
        assert report['host'] == 'Mac-2.homenet.telecomitalia.it' and report['threads'] == 8
        assert request['grids_level'] == 4 and request['scf_conv_tol'] == 1e-10
        assert not request['parameter_fitting'] and not request['geometry_optimization']
        assert len(report['atomization_rows']) == len(report['statistics_common_molecules']) == count
        for model, points in report['scf_results'].items():
            for name, point in points.items():
                assert point['converged'] and point['parameters'] == request['models'][model]
                assert point['fock_commutator_norm'] < 1e-4
                assert math.isfinite(point['energy_hartree'])
                assert abs(point['electrons'] - round(point['electrons'])) < 1e-7
                assert len(point['checkpoint_sha256']) == 64
            errors = []
            for row in report['atomization_rows']:
                # Atomic records have one-character/element symbols; molecular
                # symbols are an ASE concatenation of chemical element labels.
                import re
                name = row['molecule']
                records = request['geometry_and_thermochemistry_records']
                record = records[name]
                elements = re.findall(r'[A-Z][a-z]?', record['symbols'])
                assert ''.join(elements) == record['symbols']
                reference = -record['enthalpy'] + record['ZPE'] + record['thermal correction']
                reference += sum(records[e]['enthalpy'] - records[e]['thermal correction'] for e in elements)
                atomization = (sum(points[e]['energy_hartree'] for e in elements) - points[name]['energy_hartree']) * HA_KCAL
                assert abs(reference - row['reference_atomization_kcal_mol']) < 1e-10
                assert abs(atomization - row[model]['atomization_kcal_mol']) < 1e-9
                error = atomization - reference
                assert abs(error - row[model]['error_kcal_mol']) < 1e-9
                errors.append(error)
            stats = report['statistics'][model]
            assert abs(sum(map(abs, errors)) / count - stats['MAE_kcal_mol']) < 1e-9
            assert abs(math.sqrt(sum(x*x for x in errors)/count) - stats['RMSE_kcal_mol']) < 1e-9
        verified.append(dict(folder=folder, molecules=count, result_sha256=sha(base/'result.json')))
    f12 = json.loads((docs/'g2_1_3f12/basis_subset_manifest.json').read_text())
    assert sha(code/'run_g2_1_3f12.py') == f12['wrapper_sha256']
    assert sha(code/'packaged_3f12.py') == request['basis_loader_sha256']
    assert sha(root/'packages/matrix-qm/src/matrix_qm/basis_sets/3F12red.gbs') == request['basis_sha256'] == f12['basis_validation']['canonical_sha256']
    assert len(f12['omitted']) == 13
    print(json.dumps(dict(status='PASS', reports=verified), indent=2))


if __name__ == '__main__':
    main()
