"""Read-only numerical audit of a completed Shepard fit; no model selection."""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(root,name):
    host=host_identity()
    from matrix_core import atomic_json_write
    from matrix_kinetics.capture_shepard import ShepardCaptureResidual
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from refit_capture_shepard import ray_geometry
    out=root/name
    base=ShepardCaptureResidual.from_dict(json.loads((out/'baseline_residual.json').read_text()))
    final=ScanCompletedPairInteraction.from_dict(json.loads((out/'model.json').read_text()))
    reference=Path('/Users/vincenzobarone/CodexRuns/bane-faithful-reference-20261211')/name
    data=np.load(reference/'fit_root_followed/endpoints.npz');held=data['held']
    q,jac=final.parent.chart.jets(data['xyz'][held]);dq=np.einsum('nka,nap->nkp',data['frames'][held],jac)
    common=final.parent.pair.predict_jets(data['xyz'][held],data['frames'][held])
    be,bg=base.predict(q,dq);before=common+np.column_stack((be,bg))
    obs=np.column_stack((data['energies'][held,0],data['derivatives'][held,0]))
    e=abs(before-obs)
    report=dict(host=host,diagnostic_only=True,model_changed=False,control_targets_used_for_selection=False,
        baseline_validation_E=float(e[:,0].max()),baseline_validation_G=float(e[:,1:].max()),
        curvature_norm=float(np.linalg.norm(final.parent.residual.field.theta)),
        largest_curvature_parameter=float(abs(final.parent.residual.field.theta).max()),
        local_curvature_max=float(abs(base.field.second).max()),
        local_length_min=float(base.field.lengths.min()),local_length_max=float(base.field.lengths.max()))
    # Check that the exported exact affine design reproduces the scalar model,
    # including source tying, molecular symmetry and derivatives of weights.
    old=ScanCompletedPairInteraction.from_dict(json.loads((reference/'qualification/final_scan_complete/model.json').read_text()))
    patch=old.patches[0];r=np.linspace(*[patch.electronic.record['radii'][i] for i in (0,-1)],81)
    xyz,frames=ray_geometry(patch,data,r);qq,jj=final.parent.chart.jets(xyz);dd=np.einsum('nka,nap->nkp',frames,jj)
    fe,fg,design=base.predict(qq,dd,True)
    after=final.parent.residual.predict(qq,dd)
    delta=np.column_stack(after)-np.column_stack((fe,fg))
    report['affine_scalar_design_max_error']=float(abs(delta-design@final.parent.residual.field.theta).max())
    p=np.load(out/'cycle0.npz');a=p['matrix'];b=p['rhs'];theta=p['theta']
    norm=np.linalg.norm(a,axis=1)
    report['constraint_nonzero_magnitudes']=dict(min=float(abs(a[a!=0]).min()),max=float(abs(a).max()),
        nonzeros=int(np.count_nonzero(a)),pruned=0)
    report['zero_shape_rows_with_positive_rhs']=int(np.count_nonzero((norm==0)&(b>1e-8)))
    report['max_shape_violation_hartree_per_angstrom']=float(max(0.,np.max(b-a@theta))*1e-4)
    report['shape_matrix_numerical_rank']=int(np.linalg.matrix_rank(a))
    atomic_json_write(out/'numerical_diagnostic.json',report,allow_nan=False)
    print(json.dumps(dict(case=name,**report)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('name');a=p.parse_args();run(a.root,a.name)
