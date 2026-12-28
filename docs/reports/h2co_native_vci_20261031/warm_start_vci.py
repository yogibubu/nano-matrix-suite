"""Block variational refinement using a previously validated eigenspace."""
import warnings
import numpy as np
from scipy.sparse.linalg import LinearOperator,lobpcg


def refine(model,old_basis,old_vectors,*,maximum_iterations=80):
    lookup={tuple(s):i for i,s in enumerate(model.basis)}
    initial=np.zeros((len(model.basis),old_vectors.shape[1]))
    for row,state in enumerate(old_basis):initial[lookup[tuple(state)]]=old_vectors[row]
    np.testing.assert_allclose(initial.T@initial,np.eye(initial.shape[1]),atol=1e-9)
    def action(x):
        if x.ndim==1:return model.action(x)
        return np.column_stack([model.action(v) for v in x.T])
    # Reusing a basis on a finer grid can require no further diagonalization.
    if np.array_equal(old_basis,model.basis):
        applied=action(initial)
        projected=initial.T@applied
        energies,rotation=np.linalg.eigh((projected+projected.T)/2)
        vectors=initial@rotation;applied=applied@rotation
        residuals=np.linalg.norm(applied-vectors*energies,axis=0)
        if max(residuals)<1e-5:
            return energies,vectors,residuals,dict(iterations=0,
                maximum_residual_cm=float(max(residuals)),warnings=[],fine_grid_residual_certificate=True)
    # The complete projected diagonal, shifted near the target spectral region.
    diagonal=model.remainder.copy()
    for axis in range(model.modes):
        diagonal=np.moveaxis(np.tensordot(model.functions.T**2,diagonal,axes=(1,axis)),0,axis)
    diagonal=diagonal[model.indices]+model.harmonic
    if hasattr(model,'additional_diagonal_cm'):diagonal=diagonal+model.additional_diagonal_cm
    if np.any(diagonal<=0):raise ArithmeticError('Positive diagonal preconditioner required')
    shift=float(initial[:,0]@model.action(initial[:,0]))
    denominator=np.maximum(diagonal-shift,.1*min(model.w))
    def precondition(x):return x/denominator if x.ndim==1 else x/denominator[:,None]
    shape=(len(model.basis),)*2
    operator=LinearOperator(shape,matvec=action,matmat=action,dtype=float)
    preconditioner=LinearOperator(shape,matvec=precondition,matmat=precondition,dtype=float)
    with warnings.catch_warnings(record=True) as caught:
        energies,vectors,history=lobpcg(operator,initial,M=preconditioner,largest=False,
            tol=1e-6,maxiter=maximum_iterations,retResidualNormsHistory=True)
    order=np.argsort(energies);energies=energies[order];vectors=vectors[:,order]
    residuals=np.linalg.norm(action(vectors)-vectors*energies,axis=0)
    np.testing.assert_allclose(vectors.T@vectors,np.eye(len(energies)),atol=1e-9)
    if max(residuals)>1e-5:raise ArithmeticError('Warm-start VCI eigensystem remains unconverged')
    return energies,vectors,residuals,dict(iterations=len(history)-2,
        maximum_residual_cm=float(max(residuals)),warnings=[str(w.message) for w in caught])
