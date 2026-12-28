"""Compare three radial forms on complete, already acquired training rays.

No electronic calls or excluded targets enter a radial-profile fit. This is
an effective one-dimensional diagnostic, not release of a molecular PES.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(case_path, source, output):
    host = host_identity()
    from matrix_core import atomic_json_write, sha256_file
    from matrix_kinetics.capture_radial_prefit import compare_radial_profiles
    from matrix_kinetics.capture_radial_prefit import __file__ as fitter_path
    from matrix_engines.capture_radial_forms import __file__ as forms_path
    import platform, scipy
    case = json.loads(case_path.read_text())
    c = json.loads((source/'construction.json').read_text())
    partner = np.array(c['fragment_atoms'][1])-1
    datafile = source/'fit_root_followed/endpoints.npz'
    data = np.load(datafile)
    request = json.loads((source/'demonstrated_scan_complete/request.json').read_text())
    lines = request['training_lines']
    reports = []
    ia,ib = case['reference_atoms_zero_based']
    for line in lines:
        indices = np.array(line,int)
        if np.intersect1d(indices,data['held']).size:raise ValueError('control entered a radial ray')
        x = data['xyz'][indices]
        radii = np.linalg.norm(x[:,ib]-x[:,ia],axis=1)
        order = np.argsort(radii);indices=indices[order];x=x[order];radii=radii[order]
        axis = (x[0,ib]-x[0,ia])/radii[0]
        expected = np.repeat(x[:1],len(x),axis=0)
        expected[:,partner] += (radii-radii[0])[:,None,None]*axis
        if not np.allclose(x,expected,atol=1.e-9,rtol=0):raise ValueError('ray is not a fixed-orientation radial translation')
        gradient = data['gradients'][indices,0].reshape(len(indices),len(c['atoms']),3)
        radial_gradient = gradient[:,partner].sum(axis=1)@axis
        result = compare_radial_profiles(radii,data['energies'][indices,0],radial_gradient,
                                        source_roles=['qm_training']*len(indices))
        result.update(training_indices=indices.tolist(),source_ids=data['ids'][indices].tolist(),
            radii_angstrom=radii.tolist(),energies_hartree=data['energies'][indices,0].tolist(),
            radial_gradients_au=radial_gradient.tolist())
        reports.append(result)
    record = dict(schema='matrix.capture.saved-radial-comparison.v1',host=host,
        source_sha256=sha256_file(datafile),case_sha256=sha256_file(case_path),
        driver_sha256=sha256_file(__file__),rays=reports,new_qm_points=0,
        implementation_sha256={str(p):sha256_file(p) for p in (fitter_path,forms_path)},
        software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        independent_controls_unchanged=True,independent_controls_used=False,
        production_field_qualified=False,
        scope='complete fixed-orientation training rays; no multidimensional or angular validation')
    atomic_json_write(output,record,allow_nan=False)
    for i,ray in enumerate(reports):
        print(json.dumps(dict(ray=i,preferred=ray['preferred_by_training_cv'],
            fits=[{k:fit[k] for k in ('form','training_cv','max_energy_error_hartree',
                'max_radial_gradient_error_au','all_optimizers_converged')} for fit in ray['fits']])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('case','source','output'):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.case,a.source,a.output)
