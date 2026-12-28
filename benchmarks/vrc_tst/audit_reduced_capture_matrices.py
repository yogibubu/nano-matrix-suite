"""Read-only condition and objective-regularization audit of a saved problem."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import svdvals
from two_molecular_reactions import host_identity


def run(candidate,output):
    host=host_identity()
    from matrix_kinetics.capture_reduced_global import regularize_quadratic_matrix
    from matrix_core import atomic_json_write,sha256_file
    source=candidate/'problem.npz';a=np.load(source)
    d=a['data_matrix'];b=a['bend_matrix'];r=a['regularizer']
    h=d.T@d+r+b.T@b
    regularized,condition=regularize_quadratic_matrix(h)
    singular=svdvals(d)
    report=dict(host=host,source_sha256=sha256_file(source),driver_sha256=sha256_file(__file__),
        rows=d.shape[0],variables=d.shape[1],data_design_condition=float(singular[0]/singular[-1]),
        data_largest_singular=float(singular[0]),data_smallest_singular=float(singular[-1]),
        quadratic_matrix_regularization=condition,new_coefficient_solves=0,new_qm=0,
        constraint_thresholds_changed=False,scope='Read-only construction of the approved smoothing matrix; feasibility is a separate solve.')
    atomic_json_write(output,report,allow_nan=False);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('candidate',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.candidate,a.output)
