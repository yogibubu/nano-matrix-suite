"""Full finite HO configuration space with direct native-PES quadrature.

The kinetic operator is constant and diagonal in dimensionless Cartesian
normal coordinates. The callback potential is not Taylor expanded. Gauss--
Hermite integration and configuration-space convergence are independent.
"""
from math import comb
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh


def shell_basis(modes, cutoff):
    rows=[]
    def visit(prefix, mode, left):
        if mode==modes:
            rows.append(tuple(prefix)); return
        for n in range(left+1):visit(prefix+[n],mode+1,left-n)
    visit([],0,cutoff)
    return np.asarray(sorted(rows,key=lambda s:(sum(s),s)),np.int64)


class NativeGalerkin:
    def __init__(self, frequencies_cm, cutoff, grid_order, potential_cm, *, maximum_grid_points=6_000_000):
        self.w=np.asarray(frequencies_cm,float)
        if (self.w.ndim!=1 or not len(self.w) or np.any(self.w<=0)
                or not np.all(np.isfinite(self.w)) or isinstance(cutoff,bool)
                or not isinstance(cutoff,int) or cutoff<1 or isinstance(grid_order,bool)
                or not isinstance(grid_order,int) or grid_order<cutoff+1):
            raise ValueError('Positive frequencies and a resolved finite HO basis required')
        self.modes=len(self.w);self.cutoff=cutoff;self.grid_order=grid_order
        if grid_order**self.modes>maximum_grid_points or comb(self.modes+cutoff,self.modes)>50000:
            raise MemoryError('Native quadrature exceeds declared grid or configuration budget')
        self.basis=shell_basis(self.modes,cutoff);self.indices=tuple(self.basis.T)
        self.axis,weights=np.polynomial.hermite.hermgauss(grid_order)
        self.functions=np.empty((grid_order,cutoff+1))
        self.functions[:,0]=np.sqrt(weights)/np.pi**.25
        self.functions[:,1]=np.sqrt(2)*self.axis*self.functions[:,0]
        for n in range(2,cutoff+1):
            self.functions[:,n]=np.sqrt(2/n)*self.axis*self.functions[:,n-1]-np.sqrt((n-1)/n)*self.functions[:,n-2]
        np.testing.assert_allclose(self.functions.T@self.functions,np.eye(cutoff+1),atol=1e-12)
        self.grid_shape=(grid_order,)*self.modes
        self.harmonic=(self.basis+.5)@self.w
        harmonic_potential=np.zeros(self.grid_shape)
        for i,w in enumerate(self.w):
            shape=[1]*self.modes;shape[i]=grid_order
            harmonic_potential+=.5*w*(self.axis**2).reshape(shape)
        value=np.asarray(potential_cm)
        if value.shape!=self.grid_shape or np.iscomplexobj(value) or not np.all(np.isfinite(value)):
            raise ValueError('A finite complete direct-potential quadrature grid is required')
        self.remainder=value-harmonic_potential
        self.operator=LinearOperator((len(self.basis),)*2,matvec=self.action,dtype=float)

    def lift(self, coefficients):
        values=np.zeros((self.cutoff+1,)*self.modes)
        values[self.indices]=coefficients
        for axis in range(self.modes):
            values=np.moveaxis(np.tensordot(self.functions,values,axes=(1,axis)),0,axis)
        return values

    def project(self, values):
        for axis in range(self.modes):
            values=np.moveaxis(np.tensordot(self.functions.T,values,axes=(1,axis)),0,axis)
        return values[self.indices]

    def action(self, coefficients):
        return self.harmonic*coefficients+self.project(self.remainder*self.lift(coefficients))

    def solve(self, levels=20):
        if not 0<levels<len(self.basis):raise ValueError('Level count must be below basis dimension')
        if len(self.basis)<=64:
            matrix=np.column_stack([self.action(v) for v in np.eye(len(self.basis))])
            np.testing.assert_allclose(matrix,matrix.T,atol=1e-9)
            energies,vectors=np.linalg.eigh(matrix);energies=energies[:levels];vectors=vectors[:,:levels]
        else:
            energies,vectors=eigsh(self.operator,k=levels,which='SA',tol=1e-11,
                v0=np.random.default_rng(3126).normal(size=len(self.basis)),maxiter=10000)
            order=np.argsort(energies);energies=energies[order];vectors=vectors[:,order]
        residuals=np.linalg.norm(np.column_stack([self.action(v) for v in vectors.T])-vectors*energies,axis=0)
        np.testing.assert_allclose(vectors.T@vectors,np.eye(levels),atol=1e-9)
        if max(residuals)>1e-5:raise ArithmeticError('Native variational eigensystem residual too large')
        return energies,vectors,residuals
