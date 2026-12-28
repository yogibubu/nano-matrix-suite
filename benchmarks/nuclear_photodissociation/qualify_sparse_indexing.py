"""Regression for sparse product spaces exceeding signed 32-bit flattened keys."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import diags,csc_matrix
from matrix_sparks.continuum.resolvent import SparseResolventBackend
from matrix_sparks.continuum.spectral import BoundaryWaves

n=50003
h=diags(np.linspace(1.,2.,n),format='csc')
s=diags(np.ones(n),format='csc')
b=csc_matrix(([1.],([n-1],[0])),shape=(n,1))
d=np.zeros((n,1));d[-1]=1.
fast=SparseResolventBackend(h,s,b,d,reuse_structure=True,permutation='NATURAL')
reference=SparseResolventBackend(h,s,b,d,reuse_structure=False,permutation='NATURAL')
energy=.3;q=np.array([[.2+.4j]])
a=fast._assemble_operator(energy,q);ref=reference._assemble_operator(energy,q)
difference=a-ref
error=float(np.max(abs(difference.data),initial=0))
waves=BoundaryWaves(np.array([.3]),np.array([.8]),np.array([.7]),np.array([-.2]))
actual=fast.evaluate(energy,waves);expected=reference.evaluate(energy,waves)
amplitude_error=float(np.max(abs(actual.amplitudes-expected.amplitudes)))
assert error<1e-14 and amplitude_error<1e-14
report=dict(status='passed',dimension=n,largest_flattened_key=n*n-1,
            operator_difference=error,amplitude_difference=amplitude_error)
Path('sparse_index_regression.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
