"""Reusable, spectrally preconditioned deflated response equations."""

from __future__ import annotations
from inspect import signature
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres, gcrotmk

_TOLERANCE = "rtol" if "rtol" in signature(gmres).parameters else "tol"


class DeflatedResponseSolver:
    """Solve (H-E)x=b outside an entire degenerate eigenspace.

    Known nonresonant Ritz roots form an exact spectral part of the
    preconditioner. A projected diagonal inverse treats its complement.
    Residual acceptance always uses the original, unpreconditioned equation.
    """

    def __init__(self, action, diagonal, energies, vectors, energy, cluster, *, precondition=True):
        self.action = action
        self.diagonal = np.asarray(diagonal, float)
        self.energies = np.asarray(energies, float)
        self.vectors = np.asarray(vectors, complex)
        self.energy = float(energy)
        self.cluster = np.asarray(cluster, int)
        self.dim = len(self.diagonal)
        self.counts = dict(solves=0, iterations=0, matvecs=0, warm_starts=0)
        if (
            self.vectors.shape != (self.dim, len(self.energies))
            or not len(self.cluster)
            or not np.all(np.isfinite(self.diagonal))
            or not np.all(np.isfinite(self.energies))
        ):
            raise ValueError("invalid deflated response eigenspace")
        self.resonant = self.vectors[:, self.cluster]
        self.scale = max(1.0, abs(self.energy))
        keep = np.ones(len(self.energies), bool)
        keep[self.cluster] = False
        self.gaps = self.energies[keep] - self.energy
        self.inverse_energies = np.zeros(len(self.energies))
        self.inverse_energies[keep] = 1.0 / self.gaps
        if np.any(abs(self.gaps) <= max(1.0e-10, 128 * np.spacing(self.scale))):
            raise ValueError("incomplete degenerate response eigenspace")
        floor = max(
            float(np.min(abs(self.gaps), initial=np.inf)) if len(self.gaps) else 0.0,
            np.sqrt(np.finfo(float).eps) * max(1.0, float(np.max(abs(self.diagonal), initial=0.0))),
        )
        gaps = self.diagonal - self.energy
        self.inverse_diagonal = 1.0 / np.where(
            abs(gaps) >= floor, gaps, np.where(gaps < 0, -floor, floor)
        )
        self.operator = LinearOperator((self.dim, self.dim), matvec=self.matvec, dtype=complex)
        self.preconditioner = (
            LinearOperator((self.dim, self.dim), matvec=self.precondition, dtype=complex)
            if precondition
            else None
        )
        self.warm = {}

    def project(self, x):
        return self.resonant @ (self.resonant.conj().T @ x)

    def matvec(self, x):
        self.counts["matvecs"] += 1
        return self.action(x) - self.energy * x + self.scale * self.project(x)

    def precondition(self, x):
        normal = x - self.vectors @ (self.vectors.conj().T @ x)
        normal = self.inverse_diagonal * normal
        result = normal - self.vectors @ (self.vectors.conj().T @ normal)
        if len(self.gaps):
            result += self.vectors @ (self.inverse_energies * (self.vectors.conj().T @ x))
        return result + self.project(x) / self.scale

    def solve(self, rhs, *, key=None, warm_start=None, rtol=1.0e-10, atol=1.0e-11):
        rhs = np.asarray(rhs, complex)
        rhs = rhs - self.project(rhs)
        if rhs.shape != (self.dim,) or not np.all(np.isfinite(rhs)):
            raise ValueError("invalid response right-hand side")
        self.counts["solves"] += 1
        guess = self.warm.get(key) if warm_start is None else warm_start
        if guess is not None:
            guess = np.asarray(guess, complex)
            if guess.shape != rhs.shape:
                guess = None
            else:
                guess = guess - self.project(guess)
                if np.linalg.norm(self.matvec(guess) - rhs) >= np.linalg.norm(rhs):
                    guess = None
                else:
                    self.counts["warm_starts"] += 1

        def iteration(_):
            self.counts["iterations"] += 1

        if np.linalg.norm(rhs) <= atol:
            solution = np.zeros_like(rhs)
            info = 0
        else:
            solution, info = gmres(
                self.operator,
                rhs,
                M=self.preconditioner,
                x0=guess,
                **{_TOLERANCE: rtol},
                atol=atol,
                restart=min(100, self.dim),
                maxiter=100,
                callback=iteration,
                callback_type="legacy",
            )
        solution -= self.project(solution)
        residual = float(np.linalg.norm(self.matvec(solution) - rhs))
        if info or residual > max(atol, rtol * np.linalg.norm(rhs)) * 10:
            raise RuntimeError("analytic Sternheimer response did not converge")
        if key is not None:
            self.warm[key] = solution.copy()
        return solution


def spectral_diagonal_inverse(diagonal, energies, vectors, *, shift=0j):
    """Full-space shifted inverse approximation from orthonormal Ritz columns.

    M = Q(D+shift)^-1 Q + U(E+shift)^-1 U^H, Q=I-UU^H.
    Unlike a projected Sternheimer equation, this preconditioner removes no
    component of the physical right-hand side. Approximate Ritz vectors are
    allowed; acceptance must use the original operator residual.
    """
    if np.iscomplexobj(diagonal) or np.iscomplexobj(energies):
        raise ValueError("The Hermitian diagonal and Ritz energies must be real")
    diagonal = np.asarray(diagonal, dtype=float)
    energies = np.asarray(energies, dtype=float)
    vectors = np.array(vectors, dtype=complex, copy=True)
    shift = complex(shift)
    if (diagonal.ndim != 1 or not diagonal.size or energies.ndim != 1
            or vectors.shape != (len(diagonal), len(energies))
            or len(energies) > len(diagonal)
            or not np.isfinite(diagonal).all() or not np.isfinite(energies).all()
            or not np.isfinite(vectors).all() or not np.isfinite(shift)):
        raise ValueError("Finite diagonal, Ritz energies and matching column vectors required")
    if not np.allclose(vectors.conj().T @ vectors, np.eye(len(energies)),
                       atol=1e-8, rtol=0):
        raise ValueError("Ritz columns must be orthonormal")
    gaps, spectral_gaps = diagonal + shift, energies + shift
    if np.any(abs(gaps) == 0) or np.any(abs(spectral_gaps) == 0):
        raise ValueError("A preconditioner denominator is zero")
    inverse = 1. / gaps
    inverse_energies = 1. / spectral_gaps
    adjoint = vectors.conj().T.copy()

    def apply(value):
        value = np.asarray(value, dtype=complex).reshape(-1)
        if value.shape != diagonal.shape or not np.isfinite(value).all():
            raise ValueError("Invalid preconditioner vector")
        coefficients = adjoint @ value
        normal = inverse * (value - vectors @ coefficients)
        return (normal - vectors @ (adjoint @ normal)
                + vectors @ (inverse_energies * coefficients))

    result = LinearOperator((len(diagonal), len(diagonal)), matvec=apply, dtype=complex)

    def undo(value):
        # Invert Q G^-1 Q on the constrained complement, then the Ritz block.
        # This is used only to restore already computed Arnoldi products.
        from scipy.linalg import solve
        value = np.asarray(value, dtype=complex)
        if value.shape != diagonal.shape or not np.isfinite(value).all():
            raise ValueError('Invalid inverse-preconditioner vector')
        coefficients = adjoint @ value
        normal = gaps * (value - vectors @ coefficients)
        if len(energies):
            gu = gaps[:, None] * vectors
            normal -= gu @ solve(adjoint @ gu, adjoint @ normal,
                                 assume_a='gen', check_finite=False)
        return normal + vectors @ (spectral_gaps * coefficients)

    result.inverse_action = undo
    return result


def block_bfgs_diagonal_inverse(diagonal,vectors,products,*,shift=0j):
    """Shifted inverse of a positive block-BFGS model, using original A U.

    M=D-DU(U^H DU)^-1 U^H D+AU(U^H AU)^-1 AU^H.
    The full electronic operator is never replaced by this step model.
    """
    from scipy.linalg import lu_factor,lu_solve
    if np.iscomplexobj(diagonal):raise ValueError('A real Hermitian diagonal is required')
    diagonal=np.asarray(diagonal,float)
    u,au=np.asarray(vectors,complex),np.asarray(products,complex)
    if (diagonal.ndim!=1 or u.ndim!=2 or au.shape!=u.shape or u.shape[0]!=len(diagonal)
            or not np.isfinite(diagonal).all() or not np.isfinite(u).all()
            or not np.isfinite(au).all() or not np.isfinite(shift)
            or not np.allclose(u.conj().T@u,np.eye(u.shape[1]),atol=1e-8,rtol=0)):
        raise ValueError('Finite diagonal and orthonormal original-operator pairs required')
    rank=u.shape[1];gaps=diagonal+shift
    if np.any(diagonal<=0) or np.any(abs(gaps)==0):
        raise np.linalg.LinAlgError('A positive diagonal BFGS seed is required')
    inverse=1/gaps
    if not rank:
        return LinearOperator((len(diagonal),len(diagonal)),matvec=lambda x:inverse*x,dtype=complex)
    du=diagonal[:,None]*u
    hd=u.conj().T@du;ha=u.conj().T@au
    if np.linalg.norm(ha-ha.conj().T)>1e-8*max(1.,np.linalg.norm(ha)):
        raise ValueError('BFGS products do not represent a Hermitian original operator')
    ha=(ha+ha.conj().T)/2;hd=(hd+hd.conj().T)/2
    if np.min(np.linalg.eigvalsh(ha))<=0:
        raise np.linalg.LinAlgError('The block BFGS secant curvature is not positive')
    low=np.hstack((du,au));scales=np.linalg.norm(low,axis=0)
    if np.any(scales==0):raise np.linalg.LinAlgError('Singular BFGS update factors')
    low=low/scales
    cinverse=np.zeros((2*rank,2*rank),complex)
    cinverse[:rank,:rank]=-hd;cinverse[rank:,rank:]=ha
    cinverse=cinverse/scales[:,None]/scales[None,:]
    weighted=inverse[:,None]*low;adjoint=low.conj().T.copy()
    small=cinverse+adjoint@weighted
    condition=float(np.linalg.cond(small))
    if not np.isfinite(condition) or condition>1/np.sqrt(np.finfo(float).eps):
        raise np.linalg.LinAlgError('The block BFGS inverse is numerically ill-conditioned')
    factor=lu_factor(small)
    def apply(value):
        value=np.asarray(value,complex).reshape(-1)
        if value.shape!=diagonal.shape or not np.isfinite(value).all():
            raise ValueError('Invalid preconditioner vector')
        scaled=inverse*value
        return scaled-weighted@lu_solve(factor,adjoint@scaled)
    result=LinearOperator((len(diagonal),len(diagonal)),matvec=apply,dtype=complex)
    result.condition_number=condition
    return result


def restored_gmres_products(basis, rotated_hessenberg, givens, inverse_preconditioner, shift):
    """Restore original A V from an existing left-preconditioned SciPy cycle.

    Undo the stored Givens rotations and the existing preconditioner; no new
    electronic matrix product is needed. The last, unfinished column is absent.
    """
    v, h, rotations = map(np.asarray, (basis, rotated_hessenberg, givens))
    m = len(h)
    if (v.ndim != 2 or v.shape[0] != m+1 or h.shape[1:] != (m+1,)
            or rotations.shape != (m, 2) or not np.isfinite(v).all()
            or not np.isfinite(h).all() or not np.isfinite(rotations).all()):
        raise ValueError('Incompatible finite Arnoldi checkpoint arrays')
    raw = np.array(h, dtype=complex, copy=True)
    for column in range(m):
        for k in range(column, -1, -1):
            c, s = rotations[k]
            left, right = raw[column, k:k+2].copy()
            raw[column, k] = c.conjugate()*left - s*right
            raw[column, k+1] = s.conjugate()*left + c*right
    preconditioned = raw @ v
    return np.asarray([inverse_preconditioner(w) - shift*x
                       for w, x in zip(preconditioned, v[:m], strict=True)])


class RecycledShiftedResponse:
    """Native SciPy GCROT with exact images shared across frequency branches.

    Observed search directions supply a small Rayleigh--Ritz preconditioner
    nearest the laser. They never replace the full physical operator.
    """

    def __init__(self, action, diagonal, *, target, space=20, restart=40,
                 max_cycles=30, energies=None, vectors=None,
                 initial_vectors=None, initial_products=None,preconditioner_strategy='bfgs',
                 hermitian=True,archive_capacity=None,inverse_factory=None):
        self.action = action
        self.inverse_factory = inverse_factory
        self.diagonal = np.asarray(diagonal, float)
        self.target = float(target)
        if preconditioner_strategy not in ('spectral','bfgs','least_residual'):
            raise ValueError('Select spectral, block-BFGS or least-residual preconditioning')
        self.hermitian=bool(hermitian)
        if not self.hermitian and preconditioner_strategy!='least_residual':
            raise ValueError('Non-Hermitian response requires least-residual preconditioning')
        self.preconditioner_strategy=preconditioner_strategy
        self.preconditioner_fallbacks=0
        self.last_preconditioner='diagonal'
        if (self.diagonal.ndim != 1 or not self.diagonal.size
                or not np.isfinite(self.diagonal).all() or not np.isfinite(target)
                or min(space, restart, max_cycles) < 1
                or any(int(v) != v for v in (space, restart, max_cycles))):
            raise ValueError('Finite diagonal and positive recycling budgets required')
        self.space = min(int(space), len(self.diagonal))
        self.restart, self.max_cycles = int(restart), int(max_cycles)
        self.archive_capacity=max(self.space,4*self.restart)
        if archive_capacity is not None:
            if int(archive_capacity)!=archive_capacity or archive_capacity<self.space:
                raise ValueError('Archive capacity must be an integer at least the recycling space')
            self.archive_capacity=int(archive_capacity)
        self.archive_vectors,self.archive_products=[],[]
        self.coarse_vectors,self.coarse_products=[],[]
        self._archive_ready=False
        self.energies, self.vectors = energies, vectors
        self.search, self.images, self.pending = [], [], []
        self.recycled = []
        self.matvecs = 0
        self.last_input = self.last_product = None
        self.last_ritz_energies = []
        self.dependent_recycle_directions=0
        if (initial_vectors is None) != (initial_products is None):
            raise ValueError('Both original vectors and original operator products are required')
        if initial_vectors is not None:
            x, ax = np.asarray(initial_vectors), np.asarray(initial_products)
            if (x.ndim != 2 or x.shape != ax.shape or x.shape[1] != len(self.diagonal)
                    or not np.isfinite(x).all() or not np.isfinite(ax).all()):
                raise ValueError('Incompatible finite recycled operator pairs')
            self.search = [np.array(row, complex, copy=True) for row in x]
            self.images = [np.array(row, complex, copy=True) for row in ax]
            self.archive_vectors=list(self.search)
            self.archive_products=list(self.images)

    def _refresh(self):
        from scipy.linalg import qr, solve_triangular, eigh
        if self._archive_ready and not self.pending:
            return
        if not self.pending and not self.search:
            return
        pairs = list(zip(self.archive_vectors,self.archive_products)) + self.pending
        self.pending = []
        x = np.column_stack([pair[0] for pair in pairs])
        ax = np.column_stack([pair[1] for pair in pairs])
        q, r, pivots = qr(x, mode='economic', pivoting=True, check_finite=False)
        scale = np.max(abs(np.diag(r)), initial=0.)
        cutoff = max(max(x.shape)*np.finfo(float).eps,np.sqrt(np.finfo(float).eps))*scale
        rank = int(np.count_nonzero(abs(np.diag(r)) > cutoff))
        if not rank:
            self.search, self.images = [], []
            self.archive_vectors,self.archive_products=[],[]
            self.coarse_vectors,self.coarse_products=[],[]
            self._archive_ready=True
            return
        if not self.hermitian:
            aq=solve_triangular(r[:rank,:rank].T,ax[:,pivots[:rank]].T,
                                lower=True,check_finite=False).T
            retained=min(rank,self.archive_capacity)
            self.archive_vectors=list(x[:,pivots[:retained]].T.copy())
            self.archive_products=list(ax[:,pivots[:retained]].T.copy())
            self.coarse_vectors=list(q[:,:retained].T.copy())
            self.coarse_products=list(aq[:,:retained].T.copy())
            keep=min(rank,self.space)
            self.vectors=q[:,:keep]
            self.search=list(self.vectors.T.copy())
            self.images=list(aq[:,:keep].T.copy())
            self.energies=None
            self.last_ritz_energies=[]
            self._archive_ready=True
            return
        # Check the supplied images before conditioning can amplify roundoff.
        norms=np.linalg.norm(x,axis=0)
        nonzero=norms>0
        gram=(x[:,nonzero]/norms[nonzero]).conj().T@(ax[:,nonzero]/norms[nonzero])
        error=np.linalg.norm(gram-gram.conj().T)/max(1.,np.linalg.norm(gram))
        if not np.isfinite(error) or error>1e-8:
            raise RuntimeError('Recycled products do not represent the Hermitian original operator')
        original_rank=rank
        aq = solve_triangular(r[:rank, :rank].T, ax[:, pivots[:rank]].T,
                              lower=True, check_finite=False).T
        projected = q[:,:rank].conj().T @ aq
        while rank:
            block=projected[:rank,:rank]
            error = np.linalg.norm(block-block.conj().T)/max(1.,np.linalg.norm(block))
            if np.isfinite(error) and error<=1e-8:
                break
            # Nearly dependent saved directions can amplify tiny image errors.
            # Trim only the optional recycled space, never the physical space.
            rank-=1
        if not rank:
            raise RuntimeError('No numerically Hermitian recycled subspace remains')
        self.dependent_recycle_directions+=original_rank-rank
        q=q[:,:rank];aq=aq[:,:rank];projected=projected[:rank,:rank]
        values, coefficients = eigh((projected+projected.conj().T)/2, check_finite=False)
        retained=min(rank,self.archive_capacity)
        # Durable checkpoints retain original action bytes. Repeated QR/Ritz
        # transformations of saved images can amplify roundoff near resonance.
        self.archive_vectors=list(x[:,pivots[:retained]].T.copy())
        self.archive_products=list(ax[:,pivots[:retained]].T.copy())
        self.coarse_vectors=list(q[:,:retained].T.copy())
        self.coarse_products=list(aq[:,:retained].T.copy())
        keep = np.argsort(abs(values-self.target), kind='stable')[:self.space]
        u, au = q @ coefficients[:, keep], aq @ coefficients[:, keep]
        self.energies, self.vectors = values[keep], u
        self.last_ritz_energies = self.energies.tolist()
        self.search, self.images = list(u.T.copy()), list(au.T.copy())
        self._archive_ready=True

    def _apply(self, value):
        if not np.any(value):
            return np.zeros_like(value,dtype=complex)
        if self.last_input is not None and np.array_equal(value,self.last_input):
            return self.last_product.copy()
        product = np.asarray(self.action(value))
        if product.shape != self.diagonal.shape or not np.isfinite(product).all():
            raise ValueError('Invalid original electronic operator product')
        self.matvecs += 1
        self.last_input, self.last_product = np.array(value, copy=True), np.array(product, copy=True)
        self.pending.append((self.last_input, self.last_product))
        if len(self.pending) > self.restart:
            del self.pending[0]
        return product

    def solve(self, rhs, *, shift, initial=None, tolerance=1e-9):
        rhs = np.asarray(rhs, complex)
        if (rhs.shape != self.diagonal.shape or not np.isfinite(rhs).all()
                or not np.isfinite(shift) or not np.isfinite(tolerance) or tolerance <= 0):
            raise ValueError('Finite response right-hand side, shift and tolerance required')
        start = self.matvecs
        self._refresh()
        # A separate bounded archive retains original Krylov products across
        # right-hand sides. Compressing the laser preconditioner must not
        # discard that already computed space before the next coarse solve.
        checkpoint_pairs=list(zip(self.archive_vectors,self.archive_products))
        initial_pairs=list(zip(self.coarse_vectors,self.coarse_products)) or self.recycled
        recycled_count = len(initial_pairs)
        holder = [None]

        def precondition(value):
            return holder[0] @ value

        def update(_,checkpoint_pairs=checkpoint_pairs):
            self._refresh()
            checkpoint_pairs[:]=zip(self.archive_vectors,self.archive_products)
            if self.preconditioner_strategy=='least_residual':
                columns=(np.empty((len(rhs),0),complex) if self.vectors is None
                         else self.vectors)
                images=(np.empty_like(columns) if not self.images
                        else np.asarray(self.images).T)
                holder[0]=least_residual_diagonal_inverse(self.diagonal,columns,
                    images,shift=shift,base_inverse=(None if self.inverse_factory is None
                                                   else self.inverse_factory(shift)))
                self.last_preconditioner=('least-residual coarse plus diagonal' if self.inverse_factory is None
                                         else 'least-residual coarse plus retained response inverse')
                return
            if self.preconditioner_strategy=='bfgs' and self.images:
                try:
                    holder[0]=block_bfgs_diagonal_inverse(self.diagonal,self.vectors,
                        np.asarray(self.images).T,shift=shift)
                    self.last_preconditioner='shifted block-BFGS'
                    return
                except np.linalg.LinAlgError:
                    self.preconditioner_fallbacks+=1
            if self.vectors is None:
                holder[0] = LinearOperator((len(rhs),len(rhs)),
                    matvec=lambda x: x/(self.diagonal+shift),dtype=complex)
                self.last_preconditioner='diagonal'
            else:
                holder[0] = spectral_diagonal_inverse(
                    self.diagonal,self.energies,self.vectors,shift=shift)
                self.last_preconditioner='spectral plus projected diagonal'

        operator = LinearOperator((len(rhs),len(rhs)),
                                  matvec=lambda x:self._apply(x)+shift*x,dtype=complex)
        inverse = LinearOperator(operator.shape,matvec=precondition,dtype=complex)
        # C is regenerated algebraically for this shift from the unshifted A U.
        # Reusing a prior branch's shifted/preconditioned C would be incorrect.
        cu = [(np.array(au+shift*u,copy=True),np.array(u,copy=True))
              for u,au in initial_pairs]
        update(None)
        # GCROT keeps C/U separately: retained directions must not consume the
        # requested inner Arnoldi cycle. Keep the same total inner-step budget.
        inner = self.restart
        outer_budget = max(1,self.max_cycles*self.restart//inner)
        if initial is not None and not np.any(initial):initial=None
        solution=np.zeros_like(rhs) if initial is None else np.array(initial,copy=True)
        denominator=np.linalg.norm(rhs) or 1.
        target=tolerance*.2
        product=self._apply(solution)
        residual=np.linalg.norm(product+shift*solution-rhs)/denominator
        reliable_updates=1;polishing_iterations=[];polished=False
        status=outer_budget
        for cycle in range(outer_budget):
            if residual<=target:
                status=0
                break
            previous=residual
            if residual<=np.sqrt(np.finfo(float).eps):
                # Recycled C/U images are numerical approximations. They must
                # not impose a residual floor on the final original equation.
                # Preserve the learned inverse, discard only the coarse solve.
                cu=[];polished=True
                update(None)
                solution,status=gmres(operator,rhs,x0=solution,M=inverse,
                    rtol=target,atol=0.,restart=inner,maxiter=outer_budget-cycle,
                    callback=polishing_iterations.append,callback_type='pr_norm')
                product=self._apply(solution)
                reliable_updates+=1
                residual=np.linalg.norm(product+shift*solution-rhs)/denominator
                if residual<=target:status=0
                elif not status:status=1
                break
            solution,_=gcrotmk(operator,rhs,x0=solution if np.any(solution) else None,
                M=inverse,rtol=target,atol=0.,m=inner,k=self.space,maxiter=1,
                CU=cu,discard_C=False,callback=update)
            product=self._apply(solution)
            reliable_updates+=1
            residual=np.linalg.norm(product+shift*solution-rhs)/denominator
            # The complete solution is already the next initial guess. Do not
            # reintroduce its missing image through a stale coarse recurrence.
            cu[:]=[(c,u) for c,u in cu if c is not None]
            if residual>=previous:cu=[]
        if residual<=target:status=0
        self.recycled = [(np.array(u,copy=True),np.array(c-shift*u,copy=True))
                         for c,u in cu if c is not None][-self.space:]
        if self.last_input is not None and np.array_equal(solution,self.last_input):
            product = self.last_product.copy()
        else:
            product = self._apply(solution)
        self._refresh()
        return solution,status,product,dict(
            iterations=self.matvecs-start,recycled_vectors=recycled_count,
            archived_vectors=len(self.archive_vectors),archive_capacity=self.archive_capacity,
            dependent_recycle_directions=self.dependent_recycle_directions,
            preconditioner=self.last_preconditioner,
            preconditioner_fallbacks=self.preconditioner_fallbacks,
            reliable_updates=reliable_updates,gmres_polishing=polished,
            polishing_iterations=len(polishing_iterations),
            true_relative_residual=float(residual),
            matrix_products=self.matvecs-start,
            laser_ritz_energies_hartree=self.last_ritz_energies,
            solver='scipy GCROT with original-operator recycling')


def least_residual_diagonal_inverse(diagonal,vectors,products,*,shift=0j,base_inverse=None):
    """Two-level inverse for arbitrary retained original-operator pairs.

    QR of G=(A+shift)U gives M G=U. The diagonal inverse acts on the
    orthogonal complement of range(G); no Hermitian or curvature assumption
    is made. This is a preconditioner, never a replacement of A.
    """
    from scipy.linalg import qr,solve_triangular
    d=np.asarray(diagonal);u=np.asarray(vectors);au=np.asarray(products)
    if (d.ndim!=1 or u.ndim!=2 or au.shape!=u.shape or u.shape[0]!=len(d)
            or not np.isfinite(shift) or
            any(not np.isfinite(v).all() for v in (d,u,au))):
        raise ValueError('Finite diagonal and original-operator columns required')
    gaps=d+shift
    if np.any(abs(gaps)==0):raise ValueError('A diagonal denominator is zero')
    inverse=1/gaps
    base = (lambda x: inverse*x) if base_inverse is None else (lambda x: base_inverse @ x)
    if not u.shape[1]:
        return LinearOperator((len(d),len(d)),matvec=base,dtype=complex)
    g=au+shift*u
    w,r,pivots=qr(g,mode='economic',pivoting=True,check_finite=False)
    threshold=max(g.shape)*np.finfo(float).eps*max(abs(np.diag(r)))
    rank=int(np.count_nonzero(abs(np.diag(r))>threshold))
    if not rank:raise ValueError('No independent shifted recycle images remain')
    w=w[:,:rank];r=r[:rank,:rank];columns=u[:,pivots[:rank]]
    def apply(value):
        value=np.asarray(value,dtype=complex).reshape(-1)
        if value.shape!=d.shape or not np.isfinite(value).all():
            raise ValueError('Invalid preconditioner vector')
        projected=w.conj().T@value
        return (base(value-w@projected)+
                columns@solve_triangular(r,projected,check_finite=False))
    return LinearOperator((len(d),len(d)),matvec=apply,dtype=complex)


def shifted_product_projection(vectors,products,rhs,shifts):
    """Compress repeated least-residual guesses with one full-space QR.

    Returns the retained basis, coefficients and true compressed residuals.
    Every result is an initial guess until its original action is qualified.
    """
    from scipy.linalg import qr,lstsq,solve_triangular
    v,av,b,z=map(np.asarray,(vectors,products,rhs,shifts))
    if (v.ndim!=2 or av.shape!=v.shape or b.shape!=(v.shape[1],)
            or z.ndim!=1 or not len(v) or
            any(not np.isfinite(x).all() for x in (v,av,b,z))):
        raise ValueError('Compatible finite original pairs, source and shifts required')
    q,r,pivots=qr(v.T,mode='economic',pivoting=True,check_finite=False)
    cutoff=max(max(v.shape)*np.finfo(float).eps,np.sqrt(np.finfo(float).eps))*max(abs(np.diag(r)))
    rank=int(np.count_nonzero(abs(np.diag(r))>cutoff))
    if not rank:raise ValueError('No independent saved directions remain')
    q=q[:,:rank]
    aq=solve_triangular(r[:rank,:rank].T,av[pivots[:rank]],lower=True,
                        check_finite=False).T
    _,small=qr(np.column_stack([aq,q,b]),mode='economic',check_finite=False)
    target=small[:,-1];coefficients=[];residuals=[]
    denominator=np.linalg.norm(b) or 1.
    for shift in z:
        operator=small[:,:rank]+shift*small[:,rank:2*rank]
        c,_,_,_=lstsq(operator,target,cond=1e-12,lapack_driver='gelsy')
        coefficients.append(c)
        residuals.append(float(np.linalg.norm(operator@c-target)/denominator))
    return q,aq,np.column_stack(coefficients),np.asarray(residuals)


def shifted_product_initial_guess(vectors, products, rhs, *, shift):
    """Least-residual warm start from saved, unshifted original products.

    Reuses SciPy's rank-revealing least-squares driver. This is solely an
    initial guess for a full solve, including for non-Hermitian LR operators.
    No Hermitian Ritz or positive-curvature assumption is introduced.
    """
    from scipy.linalg import lstsq
    v, av, b = map(np.asarray, (vectors, products, rhs))
    if (v.ndim != 2 or av.shape != v.shape or b.shape != (v.shape[1],)
            or not len(v) or not np.isfinite(shift) or
            any(not np.isfinite(x).all() for x in (v,av,b))):
        raise ValueError('Compatible finite original response products required')
    shifted=(av+shift*v).T
    coefficients,_,_,_=lstsq(shifted,b,cond=1e-12,lapack_driver='gelsy')
    candidate=coefficients@v
    residual=np.linalg.norm(shifted@coefficients-b)
    return candidate if np.isfinite(candidate).all() and residual < np.linalg.norm(b) else None
