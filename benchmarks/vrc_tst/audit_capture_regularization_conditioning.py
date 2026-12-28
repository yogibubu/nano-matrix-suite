"""Read-only spectral comparison of frozen capture representations, no fit."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh
from two_molecular_reactions import host_identity


def run(root,output):
    host=host_identity()
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    from matrix_core import atomic_json_write,sha256_file
    previous=Path('/Users/vincenzobarone/CodexRuns/bane-faithful-reference-20261211/reference')
    source=previous/'independent_capture/qm_observations.npz'
    data=np.load(source);x=data['xyz_angstrom'];frames=data['frames']
    model_path=previous/'pair_residual_scan_monotone/model.json'
    reference=ScanCompletedPairInteraction.from_dict(json.loads(model_path.read_text()))
    q,j=reference.parent.chart.jets(x);dq=np.einsum('nka,nap->nkp',frames,j)
    original=reference.parent.residual
    query=replace(original,points=q,directions=dq,coefficients=np.zeros(len(q)*(1+dq.shape[1])))
    native=query.covariance(q,dq)
    raw=np.load(root/'ch3oh_oh/kernel_cache/kernel_r0.5_a0.35.npy',mmap_mode='r') if (root/'ch3oh_oh/kernel_cache/kernel_r0.5_a0.35.npy').exists() else np.load(Path('/Users/vincenzobarone/CodexRuns/bane-global-pooled-20261214/ch3oh_oh/kernel_cache/kernel_r0.5_a0.35.npy'),mmap_mode='r')
    rows=[]
    for name,k in [('canonical_component_on_same_observations',native),('current_gaussian_on_same_observations',raw)]:
        scaled=np.asarray(k)/np.diag(k).mean();s=eigvalsh(.5*(scaled+scaled.T),check_finite=True)
        tolerance=np.finfo(float).eps*len(s)*s[-1]
        rows.append(dict(name=name,rows=len(s),trace_normalized=True,largest_eigenvalue=float(s[-1]),
            smallest_eigenvalue=float(s[0]),floating_rank_tolerance=float(tolerance),
            resolved_rank=int((s>tolerance).sum()),below_resolution=int((s<=tolerance).sum()),
            condition_number=float(s[-1]/s[0]) if s[0]>0 else None))
    result=dict(host=host,source_sha256=sha256_file(source),canonical_model_sha256=sha256_file(model_path),
        driver_sha256=sha256_file(__file__),new_qm=0,new_coefficients=0,all_point_count=len(x),
        canonical_kernel_kind=original.matern_kind,canonical_mixture=float(original.mixture),
        canonical_coordinate_chart=type(reference.parent.chart).__name__,spectra=rows,
        scope='Kernel components on the same observations; canonical radial completion is not represented by this covariance. No candidate selected or fitted.')
    atomic_json_write(output,result,allow_nan=False);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.root,a.output)
