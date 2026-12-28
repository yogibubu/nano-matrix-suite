"""Damped PySCF TDA response with native matrix products and existing GMRES."""

import numpy as np
from dataclasses import dataclass
import copy
from time import perf_counter
from scipy.sparse.linalg import LinearOperator, gmres

# Retain the wavelength conversion of the qualified SERS interface.
HARTREE_NM = 45.5633525


@dataclass(frozen=True)
class QualifiedResponseComponents:
    """Native-checked components imported by a frozen-reference producer."""
    reference_signature: str
    origin_bohr: tuple
    laser_nm: float
    damping_hartree: float
    vectors: np.ndarray
    diagnostics: tuple

    def __post_init__(self):
        value=np.array(self.vectors,dtype=complex,copy=True);value.setflags(write=False)
        object.__setattr__(self,'vectors',value)
        object.__setattr__(self,'diagnostics',tuple(copy.deepcopy(self.diagnostics)))

    def for_reference(self,mean_field,origin):
        from .tda_operator import _reference_signature
        if (self.reference_signature!=_reference_signature(mean_field)
                or not np.array_equal(self.origin_bohr,origin)):
            raise ValueError('Qualified components belong to another electronic reference or origin')
        return self


class PySCFIterativePolarizability:
    """Keep the complete excitation space without dense A/B allocation."""

    def __init__(
        self, mean_field, *, origin_bohr=(0.0, 0.0, 0.0), tolerance=1e-8, restart=40, max_cycles=30,
        ritz_energies=None, ritz_vectors=None, prepared_operator=None,
        df_exchange_cache=None, initial_response_vectors=None, recycle_space=0,
        initial_krylov_vectors=None, initial_krylov_products=None,
        component_callback=None, qualified_components=None,recycle_preconditioner='bfgs'
    ):
        from .tda_operator import restricted_tda_operator

        if prepared_operator is not None:
            from .tda_operator import PreparedTDAOperator
            if not isinstance(prepared_operator, PreparedTDAOperator) or df_exchange_cache is not None:
                raise ValueError('Supply one prepared operator or a cache directory')
            self.apply, self.diagonal, self.dipoles, self.metadata = prepared_operator.for_reference(mean_field)
            if not np.array_equal(self.metadata['origin_bohr'], np.asarray(origin_bohr)):
                raise ValueError('The prepared operator has a different electric-dipole origin')
        elif df_exchange_cache is not None:
            self.apply, self.diagonal, self.dipoles, self.metadata = restricted_tda_operator(
                mean_field, origin_bohr=origin_bohr, df_exchange_cache=df_exchange_cache)
        else:
            self.apply, self.diagonal, self.dipoles, self.metadata = restricted_tda_operator(
                mean_field, origin_bohr=origin_bohr)
        if not np.isfinite(tolerance) or tolerance <= 0 or restart < 1 or max_cycles < 1:
            raise ValueError("Positive response tolerance and iteration budgets are required")
        self.tolerance, self.restart, self.max_cycles = tolerance, restart, max_cycles
        self.diagnostics = []
        self.initial_response_vectors = None
        if initial_response_vectors is not None:
            initial = np.array(initial_response_vectors, dtype=complex, copy=True)
            if initial.shape != (2, 3, len(self.diagonal)) or not np.isfinite(initial).all():
                raise ValueError('Expected finite initial vectors for both branches and three axes')
            initial.setflags(write=False)
            self.initial_response_vectors = initial
        self.reference_apply = getattr(self.apply, 'reference_apply', None)
        if int(recycle_space) != recycle_space or recycle_space < 0:
            raise ValueError('Nonnegative integer recycling space required')
        if not recycle_space and (initial_krylov_vectors is not None or initial_krylov_products is not None):
            raise ValueError('Krylov pairs require enabled response recycling')
        self.recycle_space = int(recycle_space)
        self.recycle_preconditioner=recycle_preconditioner
        self.initial_krylov_vectors = initial_krylov_vectors
        self.initial_krylov_products = initial_krylov_products
        if component_callback is not None and not callable(component_callback):
            raise ValueError('The component checkpoint callback must be callable')
        self.component_callback = component_callback
        self.qualified_components=None
        if qualified_components is not None:
            if not isinstance(qualified_components,QualifiedResponseComponents):
                raise ValueError('Import qualified components through a frozen-reference producer')
            self.qualified_components=qualified_components.for_reference(mean_field,origin_bohr)
        if (ritz_energies is None) != (ritz_vectors is None):
            raise ValueError("Supply both Ritz energies and vectors")
        self.ritz_energies = self.ritz_vectors = None
        if ritz_energies is not None:
            from matrix_numerics.sternheimer import spectral_diagonal_inverse
            if np.iscomplexobj(ritz_energies):
                raise ValueError("Ritz energies must be real")
            self.ritz_energies = np.array(ritz_energies, dtype=float, copy=True)
            self.ritz_vectors = np.array(ritz_vectors, dtype=complex, copy=True)
            # Validate at a nonzero imaginary shift without applying A.
            spectral_diagonal_inverse(self.diagonal, self.ritz_energies,
                                      self.ritz_vectors, shift=1j)
            self.ritz_energies.setflags(write=False)
            self.ritz_vectors.setflags(write=False)
        self.metadata.update(
            preconditioner="diagonal" if self.ritz_vectors is None else "spectral plus projected diagonal",
            preconditioner_ritz_rank=0 if self.ritz_vectors is None else len(self.ritz_energies),
        )

    def tensor(self, *, laser_nm, damping_hartree):
        if (
            not np.isfinite([laser_nm, damping_hartree]).all()
            or min(laser_nm, damping_hartree) <= 0
        ):
            raise ValueError("Laser and damping must be positive and finite")
        n = len(self.diagonal)
        z = HARTREE_NM / laser_nm + 1j * damping_hartree
        alpha = np.zeros((3, 3), complex)
        diagnostics = []
        response_vectors = []
        completed={}
        if self.qualified_components is not None:
            saved=self.qualified_components
            if saved.laser_nm!=laser_nm or saved.damping_hartree!=damping_hartree:
                raise ValueError('Qualified components have another wavelength or damping')
            if saved.vectors.shape!=(2,3,n) or not np.isfinite(saved.vectors).all():
                raise ValueError('Invalid qualified response vectors')
            for check in saved.diagnostics:
                key=(check['branch'],check['axis'])
                if (key in completed or key[0] not in (-1,1) or key[1] not in (0,1,2)
                        or not np.isfinite(check['relative_residual'])
                        or not np.isfinite(check['cached_operator_relative_residual'])
                        or max(check['relative_residual'],check['cached_operator_relative_residual'])>self.tolerance):
                    raise ValueError('Incomplete or unqualified component certificate')
                completed[key]=check
        recycled = None
        if self.recycle_space:
            from matrix_numerics.sternheimer import RecycledShiftedResponse
            recycled = RecycledShiftedResponse(self.apply, self.diagonal,
                target=z.real, space=self.recycle_space,restart=self.restart,
                max_cycles=self.max_cycles,energies=self.ritz_energies,vectors=self.ritz_vectors,
                initial_vectors=self.initial_krylov_vectors,
                initial_products=self.initial_krylov_products,
                preconditioner_strategy=self.recycle_preconditioner)
            self.metadata.update(response_solver='SciPy GCROT',
                recycled_space=self.recycle_space,preconditioner_target_hartree=float(z.real),
                initial_preconditioner_ritz_rank=self.metadata['preconditioner_ritz_rank'],
                preconditioner='laser-targeted recycled '+self.recycle_preconditioner)
        for branch_index, sign in enumerate((-1, 1)):
            branch_vectors = []
            operator = LinearOperator(
                (n, n), matvec=lambda v: self.apply(v) + sign * z * v, dtype=complex
            )
            inverse = 1 / (self.diagonal + sign * z)
            if self.ritz_vectors is None:
                preconditioner = LinearOperator((n, n), matvec=lambda v: inverse * v, dtype=complex)
            else:
                from matrix_numerics.sternheimer import spectral_diagonal_inverse
                preconditioner = spectral_diagonal_inverse(
                    self.diagonal, self.ritz_energies, self.ritz_vectors, shift=sign*z)

            for axis, rhs in enumerate(self.dipoles):
                if (sign,axis) in completed:
                    solution=np.array(self.qualified_components.vectors[branch_index,axis],copy=True)
                    old=dict(completed[(sign,axis)])
                    old.update(reused_qualified_component=True,
                        previous_matrix_products=old.get('matrix_products',0),matrix_products=0,iterations=0,
                        previous_solve_seconds=old.get('solve_seconds'),solve_seconds=0.,
                        previous_native_check_seconds=old.get('native_check_seconds'),native_check_seconds=0.)
                    alpha[:,axis]+=2*self.dipoles@solution
                    branch_vectors.append(solution);diagnostics.append(old)
                    continue
                iterations = []
                extra = {}
                initial = None if self.initial_response_vectors is None else self.initial_response_vectors[branch_index, axis]
                solve_started=perf_counter()
                if recycled is None:
                    solution, status = gmres(
                        operator,rhs.astype(complex),x0=initial,M=preconditioner,
                        rtol=self.tolerance * 0.2,atol=0.0,restart=self.restart,
                        maxiter=self.max_cycles,callback=iterations.append,callback_type="pr_norm")
                    shifted_product = operator @ solution
                else:
                    solution,status,product,extra = recycled.solve(
                        rhs,shift=sign*z,initial=initial,tolerance=self.tolerance)
                    shifted_product = product+sign*z*solution
                denominator = np.linalg.norm(rhs)
                cached_residual = np.linalg.norm(shifted_product - rhs) / (
                    denominator if denominator else 1.0
                )
                residual = cached_residual
                solve_seconds=perf_counter()-solve_started
                check_started=perf_counter()
                if self.reference_apply is not None:
                    residual = np.linalg.norm(self.reference_apply(solution) + sign*z*solution - rhs) / (
                        denominator if denominator else 1.0)
                native_check_seconds=perf_counter()-check_started
                if (status or not np.isfinite(residual) or residual > self.tolerance
                        or not np.isfinite(cached_residual) or cached_residual > self.tolerance):
                    raise RuntimeError(
                        f"TDA response did not converge: status={status}, residual={residual}"
                    )
                alpha[:, axis] += 2 * self.dipoles @ solution
                branch_vectors.append(solution)
                iteration_count = extra.pop('iterations', len(iterations))
                diagnostics.append(
                    dict(
                        branch=sign,
                        axis=axis,
                        iterations=iteration_count,
                        relative_residual=float(residual),
                        cached_operator_relative_residual=float(cached_residual),
                        solve_seconds=solve_seconds,
                        native_check_seconds=native_check_seconds,
                        **extra,
                    )
                )
                if self.component_callback is not None:
                    partial=np.zeros((2,3,n),complex)
                    for j,values in enumerate(response_vectors):partial[j]=values
                    partial[branch_index,:len(branch_vectors)]=branch_vectors
                    self.component_callback(dict(branch_index=branch_index,axis=axis,
                        response_vectors=partial,diagnostics=list(diagnostics),
                        recycle_vectors=None if recycled is None else np.asarray(recycled.archive_vectors),
                        recycle_products=None if recycled is None else np.asarray(recycled.archive_products)))
            response_vectors.append(branch_vectors)
        self.diagnostics = diagnostics
        self.response_vectors = np.asarray(response_vectors)
        if recycled is not None:
            self.metadata.update(preconditioner_ritz_rank=len(recycled.search),
                preconditioner_ritz_energies_hartree=recycled.last_ritz_energies)
        if hasattr(self.apply,'contraction_metadata'):
            self.metadata.update(self.apply.contraction_metadata())
        return alpha

    def record(self, *, laser_nm, damping_hartree):
        tensor = self.tensor(laser_nm=laser_nm, damping_hartree=damping_hartree)
        return dict(
            schema="matrix.pyscf.complex_polarizability.v1",
            laser_nm=float(laser_nm),
            damping_hartree=float(damping_hartree),
            tensor_au=np.stack((tensor.real, tensor.imag), axis=-1).tolist(),
            metadata=dict(self.metadata),
            response_diagnostics=list(self.diagnostics),
        )
