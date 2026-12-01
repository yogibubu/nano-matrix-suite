"""Memory-bounded reversible factorization shared by stationary and mode solves.

The original generator qualifies every returned observable. Dense Cholesky
is selected only for genuinely dense finite matrices with a positive thermal
metric and verified reversibility; other networks retain their sparse route.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError


@dataclass(frozen=True)
class ReversibleDenseFactor:
    root: np.ndarray
    cholesky: tuple
    shift_s1: float

    def solve_symmetric(self, rhs):
        return cho_solve(self.cholesky, rhs, check_finite=False)

    def solve_population(self, source):
        return self.root * self.solve_symmetric(np.asarray(source) / self.root)


def reversible_dense_factor(generator, weights, *, shift_s1=0.,
                            maximum_bytes=256*1024**2, minimum_fill=.15):
    """Factor -D^-1 M D + shift I when the exact finite problem admits it.

    Returns None on an unsuitable matrix, nonreversible metric or failed
    positive-definiteness check. The shift targets eigenvalues; it is zero
    for stationary populations and never changes the physical generator.
    Three dense arrays are budgeted conservatively, including work space.
    """
    n=generator.shape[0];weights=np.asarray(weights,float)
    if (generator.shape!=(n,n) or weights.shape!=(n,) or not np.all(np.isfinite(weights))
            or np.any(weights<=0) or not np.isfinite(shift_s1) or shift_s1<0):
        return None
    if 3*n*n*np.dtype(float).itemsize > maximum_bytes or generator.nnz < minimum_fill*n*n:
        return None
    root=np.sqrt(weights/max(weights))
    if np.any(root==0):return None
    matrix=np.array(generator.toarray(),order='F')
    with np.errstate(over='ignore',invalid='ignore',under='ignore'):
        matrix*=root[None,:];matrix/=root[:,None]
    if not np.all(np.isfinite(matrix)):return None
    scale=max(float(np.max(abs(matrix))),np.finfo(float).tiny)
    # Do not silently turn a driven/nonreversible network into a thermal one.
    if np.max(abs(matrix-matrix.T))>1e-10*scale:return None
    matrix+=matrix.T;matrix*= -.5
    matrix.flat[::n+1]+=shift_s1
    try:factor=cho_factor(matrix,lower=True,overwrite_a=True,check_finite=False)
    except LinAlgError:return None
    return ReversibleDenseFactor(root,factor,float(shift_s1))
