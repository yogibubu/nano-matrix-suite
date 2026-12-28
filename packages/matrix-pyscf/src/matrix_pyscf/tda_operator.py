"""Matrix-free occupied/virtual TDA extraction from a converged PySCF object."""

from threading import RLock
from dataclasses import dataclass
import copy
import hashlib
import json

import numpy as np


def restricted_tda_operator(mf, *, origin_bohr=(0.0, 0.0, 0.0),
                            df_exchange_cache=None, auxiliary_blocksize=32):
    """Reuse PySCF's native TDA action; do not form A or change the reference."""
    import pyscf
    from pyscf import tdscf
    from pyscf.scf.hf import RHF

    if not isinstance(mf, RHF) or not getattr(mf, "converged", False):
        raise ValueError("Supply an already converged restricted PySCF reference")
    coefficients = np.asarray(mf.mo_coeff)
    occupations = np.asarray(mf.mo_occ)
    origin = np.asarray(origin_bohr, dtype=float)
    if (
        coefficients.ndim != 2
        or np.iscomplexobj(coefficients)
        or mf.mol.spin != 0
        or occupations.shape != (coefficients.shape[1],)
        or np.any((occupations != 0) & (occupations != 2))
        or origin.shape != (3,)
        or not np.isfinite(origin).all()
        or not np.isfinite(coefficients).all()
    ):
        raise ValueError("Expected finite real closed-shell orbitals and a Cartesian origin")
    occupied = coefficients[:, occupations == 2]
    virtual = coefficients[:, occupations == 0]
    if not occupied.shape[1] or not virtual.shape[1]:
        raise ValueError("The occupied/virtual response space is empty")
    td = tdscf.TDA(mf)
    td.singlet = True
    cache_metadata = {}
    if df_exchange_cache is None:
        native, diagonal = td.gen_vind(mf)
    else:
        from .df_tda import cached_df_action
        cached, diagonal, cache_metadata = cached_df_action(
            mf, df_exchange_cache, blocksize=auxiliary_blocksize)
        native = cached.batch
    diagonal = np.asarray(diagonal, dtype=float)
    with mf.mol.with_common_orig(origin):
        position = mf.mol.intor_symmetric("int1e_r", comp=3)
    dipoles = -np.einsum("pi,apq,qj->aij", occupied, position, virtual, optimize=True)
    n = occupied.shape[1] * virtual.shape[1]
    if diagonal.shape != (n,) or not np.isfinite(diagonal).all():
        raise ValueError("PySCF returned an invalid TDA diagonal")

    def apply(vector):
        vector = np.asarray(vector)
        if vector.shape != (n,):
            raise ValueError("The TDA action requires one occupied/virtual vector")
        if np.iscomplexobj(vector):
            values = np.asarray(native(np.stack((vector.real, vector.imag))))
            result = values[0] + 1j * values[1]
        else:
            result = np.asarray(native(vector[None]))[0]
        if result.shape != (n,) or not np.isfinite(result).all():
            raise ValueError("PySCF returned an invalid TDA product")
        return result

    apply.batch = native
    if df_exchange_cache is not None:
        apply.contraction_metadata=cached.contraction_metadata
    metadata = dict(
        backend="pyscf",
        version=pyscf.__version__,
        approximation="tda",
        gauge="length",
        origin_bohr=origin.tolist(),
        n_excitations=n,
        basis=str(mf.mol.basis),
        xc=getattr(mf, "xc", "HF"),
        ecp=str(mf.mol.ecp),
        cartesian_basis=bool(mf.mol.cart),
        charge=int(mf.mol.charge),
        atoms=[mf.mol.atom_symbol(i) for i in range(mf.mol.natm)],
        coordinates_bohr=mf.mol.atom_coords(unit="Bohr").tolist(),
        response_backend="native PySCF matrix-free TDA",
        density_fitting=hasattr(mf, "with_df"),
    )
    metadata.update(cache_metadata)
    if df_exchange_cache is not None:
        reference = None
        frozen_origin = tuple(float(x) for x in origin)

        def verify(vector):
            nonlocal reference
            if reference is None:
                reference = restricted_tda_operator(mf, origin_bohr=frozen_origin)[0]
            return reference(vector)

        apply.reference_apply = verify
    return apply, diagonal, dipoles.reshape(3, n), metadata


def _molecule_signature(molecule):
    digest = hashlib.sha256()
    for array in (molecule._atm, molecule._bas, molecule._env,
                  getattr(molecule, '_ecpbas', np.empty(0))):
        value = np.ascontiguousarray(array)
        digest.update(str((value.dtype.str, value.shape)).encode())
        if value.size:
            digest.update(memoryview(value).cast('B'))
    digest.update(str((bool(molecule.cart), molecule.charge, molecule.spin)).encode())
    return digest.hexdigest()


def _reference_signature(mf):
    digest = hashlib.sha256(_molecule_signature(mf.mol).encode())
    for array in (mf.mo_coeff, mf.mo_occ, mf.mo_energy):
        digest.update(memoryview(np.ascontiguousarray(array)).cast('B'))
    grid = getattr(mf, 'grids', None)
    if grid is not None:
        for array in (grid.coords, grid.weights):
            if array is not None:
                digest.update(memoryview(np.ascontiguousarray(array)).cast('B'))
    digest.update(json.dumps(dict(xc=getattr(mf, 'xc', 'HF'),
                  auxiliary_basis=repr(getattr(getattr(mf, 'with_df', None), 'auxbasis', None)),
                  only_dfj=bool(getattr(mf, 'only_dfj', False))), sort_keys=True).encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class PreparedTDAOperator:
    """Share one frozen operator between native root checks and damped solves."""

    reference_id: int
    reference_signature: str
    data: tuple

    def for_reference(self, mean_field):
        if id(mean_field) != self.reference_id or _reference_signature(mean_field) != self.reference_signature:
            raise ValueError('The prepared TDA operator belongs to another or changed reference')
        apply, diagonal, dipoles, metadata = self.data
        return apply, diagonal, dipoles, copy.deepcopy(metadata)


def prepare_tda_operator(mean_field, **options):
    apply, diagonal, dipoles, metadata = restricted_tda_operator(mean_field, **options)
    diagonal, dipoles = np.array(diagonal, copy=True), np.array(dipoles, copy=True)
    diagonal.setflags(write=False); dipoles.setflags(write=False)
    data = apply, diagonal, dipoles, copy.deepcopy(metadata)
    return PreparedTDAOperator(id(mean_field), _reference_signature(mean_field), data)


_NATIVE_TDA_ROOT_LOCK = RLock()


def native_tda_roots(td, *, initial_vectors=None):
    """Run native TDA with target-sized blocks and no positive-root filtering.

    Reuse a caller-supplied converged reference and optional Ritz vectors.
    The Hamiltonian, requested roots and convergence thresholds are unchanged.
    PySCF's native MAX_SPACE_INC=None selects an expansion of nstates rather
    than its default minimum of twenty. The private setting is restored even
    on failure. Calls through this entry point are serialized; unrelated
    native TDA calls must run in separate processes while this helper is active.
    Negative roots are returned for the caller to diagnose, never shifted.
    """
    from pyscf.tdscf import _lr_eig

    if not getattr(td._scf, "converged", False):
        raise ValueError("Supply an already converged SCF reference")
    if int(td.nstates) != td.nstates or td.nstates < 1:
        raise ValueError("Request a positive integer number of TDA roots")
    if initial_vectors is not None:
        initial_vectors = np.asarray(initial_vectors)
        if (initial_vectors.ndim != 2 or len(initial_vectors) != td.nstates
                or np.iscomplexobj(initial_vectors)
                or not np.isfinite(initial_vectors).all()):
            raise ValueError("Supply one finite real Ritz vector per requested root")
    with _NATIVE_TDA_ROOT_LOCK:
        old_increment = _lr_eig.MAX_SPACE_INC
        old_threshold = td.positive_eig_threshold
        try:
            _lr_eig.MAX_SPACE_INC = None
            td.positive_eig_threshold = -np.inf
            return td.kernel(x0=initial_vectors)
        finally:
            td.positive_eig_threshold = old_threshold
            _lr_eig.MAX_SPACE_INC = old_increment


def tda_stability_check(energies, residual_bounds, *, tolerance=1e-3, sign_margin=10.):
    """Assess the sign of targeted Ritz roots, not the whole TDA spectrum.

    Residuals are in hartree and may be explicit norms or conservative bounds
    from native convergence flags. This auxiliary diagnostic does not set the
    damped-response accuracy or truncate its full occupied/virtual space.
    """
    energies = np.asarray(energies)
    residual_bounds = np.asarray(residual_bounds)
    if (energies.ndim != 1 or not energies.size
            or residual_bounds.shape != energies.shape
            or np.iscomplexobj(energies) or np.iscomplexobj(residual_bounds)
            or not np.isfinite(energies).all() or not np.isfinite(residual_bounds).all()
            or np.any(residual_bounds < 0)
            or not np.isfinite([tolerance, sign_margin]).all()
            or tolerance <= 0 or sign_margin < 1):
        raise ValueError("Finite real roots and nonnegative residual bounds are required")
    margins = energies - sign_margin * residual_bounds
    passed = bool(np.all(residual_bounds <= tolerance) and np.all(margins > 0))
    return dict(passed=passed, scope="sign of targeted Ritz estimates only",
                tolerance_hartree=float(tolerance), sign_margin=float(sign_margin),
                energies_hartree=energies.tolist(),
                residual_bounds_hartree=residual_bounds.tolist(),
                guarded_margins_hartree=margins.tolist())
