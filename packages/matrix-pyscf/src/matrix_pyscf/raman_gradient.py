"""Analytic nuclear derivatives of restricted, damped singlet-TDA response.

The derivative reuses PySCF CPHF and quadratic TDA gradients, with bilinear
(no complex conjugation) continuation of their real quadratic forms. Nuclear
finite differences are not used in this implementation.

Analytical damped Raman context: Barlini and Giovannini,
arXiv:2612.38686v1 (2026). Native derivatives are supplied by PySCF;
this implementation does not redistribute eT source.
"""

import numpy as np


def _real_quadratic(gradient, ground, vector, nocc, nvir):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm == 0:
        return np.zeros_like(ground)
    value = gradient.grad_elec(((vector / norm).reshape(nocc, nvir), 0), True)
    return 0.5 * norm**2 * (value - ground)


def _complex_quadratic(evaluate_real, vector):
    a, b = vector.real, vector.imag
    aa, bb = evaluate_real(a), evaluate_real(b)
    return aa - bb + 1j * (evaluate_real(a + b) - aa - bb)


def _worker_state(mf):
    """Transfer the converged reference, never an SCF job or a response model."""
    from pyscf.dft.rks import RKS

    if type(mf) is not RKS or any(
        callable(vars(mf).get(name))
        for name in ("get_hcore", "get_jk", "gen_response", "nuc_grad_method", "get_ovlp")
    ):
        raise ValueError("Parallel derivatives require an unmodified native RKS reference")
    names = (
        "level",
        "atom_grid",
        "radi_method",
        "becke_scheme",
        "prune",
        "radii_adjust",
        "atomic_radii",
        "alignment",
        "cutoff",
    )
    return dict(
        mol=mf.mol.dumps(),
        xc=mf.xc,
        omega=mf.omega,
        max_memory=mf.max_memory,
        mo_coeff=mf.mo_coeff,
        mo_occ=mf.mo_occ,
        mo_energy=mf.mo_energy,
        e_tot=mf.e_tot,
        direct_scf_tol=mf.direct_scf_tol,
        grids={name: getattr(mf.grids, name) for name in names if hasattr(mf.grids, name)},
        coordinates=mf.grids.coords,
        weights=mf.grids.weights,
        non0tab=mf.grids.non0tab,
        screen_index=mf.grids.screen_index,
    )


def _initialize_worker(state, ground, cphf_tolerance, max_cycles, threads):
    from pyscf import dft, gto, lib, tdscf

    global _worker_gradient, _worker_ground, _worker_shape
    lib.num_threads(threads)
    mol = gto.loads(state["mol"])
    mol.verbose = 0
    mf = dft.RKS(mol)
    for name in (
        "xc",
        "max_memory",
        "mo_coeff",
        "mo_occ",
        "mo_energy",
        "e_tot",
        "direct_scf_tol",
    ):
        setattr(mf, name, state[name])
    if state["omega"] is not None:
        mf.omega = state["omega"]
    mf.converged = True
    mf.verbose = 0
    for name, value in state["grids"].items():
        setattr(mf.grids, name, value)
    mf.grids.coords, mf.grids.weights = state["coordinates"], state["weights"]
    mf.grids.non0tab = state["non0tab"]
    mf.grids.screen_index = state["screen_index"]
    td = tdscf.TDA(mf)
    td.singlet = True
    _worker_gradient = td.nuc_grad_method()
    _worker_gradient.cphf_conv_tol = cphf_tolerance
    _worker_gradient.cphf_max_cycle = max_cycles
    _worker_ground = ground
    nocc = np.count_nonzero(mf.mo_occ)
    _worker_shape = (nocc, mf.mo_coeff.shape[1] - nocc)


def _worker_quadratic(vector):
    return _complex_quadratic(
        lambda value: _real_quadratic(_worker_gradient, _worker_ground, value, *_worker_shape),
        vector,
    )


def _worker_dipole_derivatives(arguments):
    atoms, origin, tolerance, cycles = arguments
    return atoms, _dipole_nuclear_derivatives(
        _worker_gradient.base._scf,
        origin,
        tolerance,
        cycles,
        atoms=atoms,
    )


def _dipole_nuclear_derivatives(mf, origin_bohr, cphf_tolerance, max_cycles, *, atoms=None):
    """Differentiate ov length dipoles in the symmetric orthonormal MO gauge."""
    from pyscf.hessian import rhf as rhf_hessian

    mol = mf.mol
    c = mf.mo_coeff
    occ = mf.mo_occ > 0
    no = np.count_nonzero(occ)
    atoms = list(range(mol.natm)) if atoms is None else list(atoms)
    hessian = mf.Hessian()
    h1 = hessian.make_h1(c, mf.mo_occ, atmlst=atoms)
    # The native Hessian helper takes its tolerance from the SCF object.
    reference = mf.copy()
    reference.conv_tol_cpscf = cphf_tolerance
    mo1, _ = rhf_hessian.solve_mo1(
        reference,
        mf.mo_energy,
        c,
        mf.mo_occ,
        h1,
        max_cycle=max_cycles,
        atmlst=atoms,
        max_memory=mf.max_memory,
        verbose=mf.verbose,
    )
    overlap1 = -mol.intor("int1e_ipovlp", comp=3)
    with mol.with_common_orig(origin_bohr):
        position = mol.intor_symmetric("int1e_r", comp=3)
        ket_derivative = mol.intor("int1e_irp", comp=9).reshape(3, 3, mol.nao, mol.nao)
    result = np.empty((len(atoms), 3, 3, no, c.shape[1] - no))
    overlap = mf.get_ovlp()
    slices = mol.aoslice_by_atom()
    for row, atom in enumerate(atoms):
        _, _, p0, p1 = slices[atom]
        s1 = np.zeros((3, mol.nao, mol.nao))
        s1[:, p0:p1] += overlap1[:, p0:p1]
        s1[:, :, p0:p1] += overlap1[:, p0:p1].transpose(0, 2, 1)
        smo = np.einsum("pi,xpq,qj->xij", c, s1, c, optimize=True)
        u = -0.5 * smo
        u[:, :, :no] = np.einsum("pi,pq,xqj->xij", c, overlap, mo1[atom], optimize=True)
        u[:, :no, no:] = -u[:, no:, :no].transpose(0, 2, 1) - smo[:, :no, no:]
        c1 = np.einsum("pi,xij->xpj", c, u, optimize=True)
        r1 = np.zeros((3, 3, mol.nao, mol.nao))
        r1[:, :, :, p0:p1] -= ket_derivative[:, :, :, p0:p1]
        r1[:, :, p0:p1, :] -= ket_derivative[:, :, :, p0:p1].transpose(0, 1, 3, 2)
        result[row] = -(
            np.einsum("xpi,apq,qj->xaij", c1[:, :, :no], position, c[:, no:], optimize=True)
            + np.einsum("pi,axpq,qj->xaij", c[:, :no], r1, c[:, no:], optimize=True)
            + np.einsum("pi,apq,xqj->xaij", c[:, :no], position, c1[:, :, no:], optimize=True)
        )
    return result.reshape(len(atoms), 3, 3, -1)


class AnalyticTDAPolarizabilityGradient:
    """Analytic complex 3x3 polarizability Jacobian in bohr^3 per bohr.

    Supply an already converged real closed-shell conventional RKS reference.
    DF and solvent response models are rejected rather than silently replaced.
    B3LYP and CAM-B3LYP share PySCF's native range-separated kernels.
    """

    def __init__(
        self,
        mean_field,
        *,
        origin_bohr=(0.0, 0.0, 0.0),
        tolerance=1e-9,
        cphf_tolerance=1e-10,
        max_cycles=100,
        workers=1,
        worker_threads=1,
    ):
        from .damped_response import PySCFIterativePolarizability
        from pyscf import dft, tdscf

        if not isinstance(mean_field, dft.rks.RKS):
            raise ValueError("Analytic TDA Raman requires a restricted RKS reference")
        if getattr(mean_field, "with_df", None) is not None:
            raise NotImplementedError(
                "Analytic TDA gradients require conventional integrals, not DF"
            )
        if getattr(mean_field, "with_solvent", None) is not None:
            raise NotImplementedError("Solvent response derivatives are not implemented")
        if not np.isfinite(cphf_tolerance) or cphf_tolerance <= 0 or max_cycles < 1:
            raise ValueError("Positive CPHF tolerance and iteration budget are required")
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v < 1
            for v in (workers, worker_threads)
        ):
            raise ValueError("Positive integer worker and thread counts are required")
        self.workers, self.worker_threads = workers, worker_threads
        self.provider = PySCFIterativePolarizability(
            mean_field,
            origin_bohr=origin_bohr,
            tolerance=tolerance,
            max_cycles=max_cycles,
        )
        nocc = np.count_nonzero(mean_field.mo_occ)
        if np.any(mean_field.mo_occ[:nocc] != 2) or np.any(mean_field.mo_occ[nocc:] != 0):
            raise ValueError("Native analytic gradients require occupied orbitals before virtuals")
        self.mf = mean_field
        self.origin = np.asarray(origin_bohr, dtype=float)
        self.cphf_tolerance, self.max_cycles = cphf_tolerance, max_cycles
        td = tdscf.TDA(mean_field)
        td.singlet = True
        self.gradient = td.nuc_grad_method()
        self.gradient.cphf_conv_tol = cphf_tolerance
        self.gradient.cphf_max_cycle = max_cycles
        self._d1 = None
        self._ground = None
        self.diagnostics = {}

    def _real_quadratic(self, vector):
        no = np.count_nonzero(self.mf.mo_occ)
        return _real_quadratic(
            self.gradient, self._ground, vector, no, self.mf.mo_coeff.shape[1] - no
        )

    def _quadratic(self, vector):
        return _complex_quadratic(self._real_quadratic, vector)

    def _log(self, message, *args):
        if getattr(self.mf, "verbose", 0) >= 4:
            from pyscf.lib import logger

            logger.info(self.mf, message, *args)

    def tensor_and_gradient(self, *, laser_nm, damping_hartree):
        self._log("Complex TDA Raman: damped field response")
        alpha = self.provider.tensor(laser_nm=laser_nm, damping_hartree=damping_hartree)
        workers = getattr(self, "workers", 1)
        quadratics = None
        if workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing

            if self._ground is None:
                no = np.count_nonzero(self.mf.mo_occ)
                self._ground = self.gradient.grad_elec(
                    (np.zeros((no, self.mf.mo_coeff.shape[1] - no)), 0),
                    True,
                )
            state = _worker_state(self.mf)
            # Spawn avoids forking an initialized OpenMP/BLAS runtime.
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize_worker,
                initargs=(
                    state,
                    self._ground,
                    self.cphf_tolerance,
                    self.max_cycles,
                    self.worker_threads,
                ),
            ) as executor:
                dipole_futures = []
                if self._d1 is None:
                    for atoms in np.array_split(
                        np.arange(self.mf.mol.natm), min(workers, self.mf.mol.natm)
                    ):
                        dipole_futures.append(
                            executor.submit(
                                _worker_dipole_derivatives,
                                (atoms.tolist(), self.origin, self.cphf_tolerance, self.max_cycles),
                            )
                        )
                futures = {}
                for branch, vectors in enumerate(self.provider.response_vectors):
                    for a in range(3):
                        for b in range(a, 3):
                            vector = vectors[a] if a == b else vectors[a] + vectors[b]
                            futures[branch, a, b] = executor.submit(_worker_quadratic, vector)
                if self._d1 is None:
                    self._d1 = np.empty((self.mf.mol.natm, 3, 3, len(self.provider.diagonal)))
                    for future in dipole_futures:
                        atoms, values = future.result()
                        self._d1[atoms] = values
                quadratics = {key: future.result() for key, future in futures.items()}
        if self._d1 is None:
            self._log("Complex TDA Raman: nuclear orbital and dipole response")
            self._d1 = _dipole_nuclear_derivatives(
                self.mf,
                self.origin,
                self.cphf_tolerance,
                self.max_cycles,
            )
            no = np.count_nonzero(self.mf.mo_occ)
            self._ground = self.gradient.grad_elec(
                (np.zeros((no, self.mf.mo_coeff.shape[1] - no)), 0),
                True,
            )
        derivative = np.zeros((self.mf.mol.natm, 3, 3, 3), complex)
        self._log("Complex TDA Raman: bilinear response-matrix derivatives")
        for index, (branch, vectors) in enumerate(
            zip(
                (-1, 1),
                self.provider.response_vectors,
                strict=True,
            )
        ):
            quadratic = (
                [self._quadratic(v) for v in vectors]
                if quadratics is None
                else [quadratics[index, a, a] for a in range(3)]
            )
            for a in range(3):
                for b in range(a, 3):
                    bilinear = (
                        quadratic[a]
                        if a == b
                        else 0.5
                        * (
                            (
                                self._quadratic(vectors[a] + vectors[b])
                                if quadratics is None
                                else quadratics[index, a, b]
                            )
                            - quadratic[a]
                            - quadratic[b]
                        )
                    )
                    value = 2 * (
                        np.einsum("Axi,i->Ax", self._d1[:, :, a], vectors[b])
                        + np.einsum("Axi,i->Ax", self._d1[:, :, b], vectors[a])
                        - bilinear
                    )
                    derivative[:, :, a, b] += value
                    if a != b:
                        derivative[:, :, b, a] += value
                    self._log(
                        "Complex TDA Raman: branch %+d, component %s%s", branch, "xyz"[a], "xyz"[b]
                    )
        if not np.isfinite(derivative).all():
            raise RuntimeError("Nonfinite analytic complex Raman derivative")
        self.diagnostics = dict(
            approximation="singlet TDA",
            nuclear_finite_differences=False,
            complex_contraction="bilinear",
            cphf_tolerance=self.cphf_tolerance,
            response=self.provider.diagnostics,
            workers=workers,
            translation_residual_au=float(np.max(abs(derivative.sum(axis=0)))),
        )
        return alpha, derivative
