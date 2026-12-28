"""Compare native TDA roots with an independent saved-matrix eigensolver."""
import json, platform, sys
from types import SimpleNamespace
import numpy as np
import pyscf
from pyscf.tdscf import _lr_eig
from pyscf.lib import logger
from matrix_pyscf.tda_operator import native_tda_roots
rng = np.random.default_rng(1729)
n = 36
mix = rng.normal(size=(n,n)) * .001
matrix = np.diag(np.linspace(-.02, .8, n)) + (mix + mix.T)/2
seed = np.eye(n)[:3]
results=[]
for adaptive in (False, True):
    sizes=[]
    td = SimpleNamespace(_scf=SimpleNamespace(converged=True), nstates=3,
                         positive_eig_threshold=-np.inf, conv_tol=1e-7)
    def kernel(x0):
        def action(x):
            sizes.append(len(x))
            return np.asarray(x) @ matrix
        def precond(r, e):
            den = np.diag(matrix) - e
            den = np.where(abs(den) < 1e-8, 1e-8, den)
            return r / den
        def pick(w,v,nroots,envs):
            idx = np.where(w > td.positive_eig_threshold)[0]
            return w[idx], v[:,idx], idx
        td.converged, e, v = _lr_eig.eigh(action,x0,precond,
            tol_residual=td.conv_tol, nroots=3,pick=pick,max_cycle=100,verbose=logger.Logger(sys.stdout,0))
        return e, v
    td.kernel=kernel
    e, v = native_tda_roots(td, initial_vectors=seed) if adaptive else td.kernel(seed)
    residuals=np.linalg.norm(np.asarray(v) @ matrix - e[:,None]*v,axis=1)
    assert all(td.converged) and max(residuals)<1e-7 and e[0]<0
    results.append(dict(target_sized=adaptive,roots=e.tolist(),
                        residuals=residuals.tolist(),action_batch_sizes=sizes))
error=float(np.max(abs(np.asarray(results[0]['roots'])-results[1]['roots'])))
assert error < 1e-12 and _lr_eig.MAX_SPACE_INC==20
out=dict(host=platform.node(),pyscf_version=pyscf.__version__,
         control='synthetic symmetric native TDA operator; no electronic calculation',
         n=36,root_tolerance=1e-7,max_root_difference=error,passed=True,results=results)
print(json.dumps(out,indent=2))
