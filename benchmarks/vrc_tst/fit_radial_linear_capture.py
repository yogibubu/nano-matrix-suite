"""Use saved radial paths to fix exp/4/6 shape before intermediate fitting."""
import argparse,json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(case,source,physical_source,output,proof):
    host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_kinetics.capture_radial_linear import fit_radial_then_intermediate
    from fit_radial_first_capture import run as complete
    datafile=source/'fit_root_followed/endpoints.npz';data=np.load(datafile)
    train=np.setdiff1d(np.arange(len(data['xyz'])),data['held'])
    lines=json.loads((source/'demonstrated_scan_complete/request.json').read_text())['training_lines']
    radial=np.unique(np.concatenate(lines))
    if np.intersect1d(radial,data['held']).size:raise ValueError('control entered radial stage')
    rows={int(index):i for i,index in enumerate(train)}
    parent=json.loads((physical_source/'demonstrated_procedure/parent_field.json').read_text())
    mapped=MappedExpPEGaussianModel.from_dict(parent['pair'])
    y=np.column_stack((data['energies'][:,0],data['derivatives'][:,0]))
    output.mkdir(parents=True,exist_ok=True)
    from matrix_kinetics.capture_radial_linear import __file__ as fitter_path
    request=dict(observations_sha256=sha256_file(datafile),physical_sha256=sha256_file(physical_source/'demonstrated_procedure/parent_field.json'),
        fitter_sha256=sha256_file(fitter_path),driver_sha256=sha256_file(__file__),new_qm_points=0,
        training_ids=data['ids'][train].tolist(),control_ids=data['ids'][data['held']].tolist())
    saved_request=output/'linear_request.json'
    if saved_request.exists() and json.loads(saved_request.read_text())!=request:
        raise ValueError('radial linear fit inputs or implementation changed')
    atomic_json_write(saved_request,request,allow_nan=False)
    def checkpoint(record):atomic_json_write(output/'linear_checkpoint.json',record,allow_nan=False)
    resume=json.loads((output/'linear_checkpoint.json').read_text()) if (output/'linear_checkpoint.json').exists() else None
    fitted,report=fit_radial_then_intermediate(mapped,data['xyz'][train],data['frames'][train],y[train],
        radial_indices=[rows[int(i)] for i in radial],source_roles=['qm_training']*len(train),checkpoint=checkpoint,resume=resume)
    report.update(observations_sha256=sha256_file(datafile),control_ids=data['ids'][data['held']].tolist(),
                  new_qm_points=0,controls_unchanged=True)
    seed=output/'linear_physical_source/demonstrated_procedure';seed.mkdir(parents=True,exist_ok=True)
    parent['pair']=fitted.to_dict();parent['residual']['coefficients']=[0.]*len(parent['residual']['coefficients'])
    atomic_json_write(seed/'parent_field.json',parent,allow_nan=False)
    atomic_json_write(output/'linear_physical_fit.json',report,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k!='exponent_search'}),flush=True)
    complete(case,source,seed.parent,output/'completed',proof)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('case','source','physical_source','output','proof'):p.add_argument(n,type=Path)
    a=p.parse_args();run(*(getattr(a,n).resolve() for n in ('case','source','physical_source','output','proof')))
