"""Frozen pre-optimization weak contraction from e342f7bd7, reference only."""
from itertools import product
import numpy as np

def contract_fourier_sine_lam_operators(surface, basis):
    """Weak linear/quadratic rotation operators on the same tensor quadrature."""
    from .lam_fourier import _validate_translation_fields
    from .lam_rotation import _lam_contraction_digest

    if (basis.diagnostics or {}).get("surface_digest") != _lam_contraction_digest(surface):
        raise ValueError("Fourier--sine surface changed; rebuild its contracted basis")
    _validate_translation_fields(surface, surface.potential_MHz, include_rotation=True)
    u = basis.vectors
    p, p2 = basis.quadrature_momenta, basis.quadrature_second_momenta
    ng, n = u.shape
    dim = surface.dimension
    f = surface.F_MHz.reshape(ng, dim, dim)
    rho = surface.rho.reshape(ng, 3, dim)
    r = surface.R_MHz.reshape(ng, 3, 3)
    linear = np.zeros((3, n, n), complex)
    quadratic = np.zeros((3, 3, n, n), complex)
    for a in range(3):
        for mu in range(dim):
            coefficient = np.sum(f[:, mu, :] * rho[:, a, :], axis=1)
            left = p[mu].conj().T @ (coefficient[:, None] * u)
            linear[a] -= left + left.conj().T
        for b in range(3):
            coefficient = r[:, a, b] + np.einsum("ni,nij,nj->n", rho[:, a], f, rho[:, b])
            quadratic[a, b] = u.conj().T @ (coefficient[:, None] * u)
    distortion = []
    for name, count in (("quartic_distortion_MHz", 5), ("sextic_distortion_MHz", 7)):
        field = getattr(surface, name)
        if field is not None:
            distortion.extend(u.conj().T @ (v[:, None] * u) for v in field.reshape(ng, count).T)
        else:
            distortion.extend(np.zeros((n, n), complex) for _ in range(count))
    distortion = np.array(distortion) if any(
        getattr(surface, x) is not None for x in ("quartic_distortion_MHz", "sextic_distortion_MHz")
    ) else np.empty((0, n, n), complex)
    extras = {}
    for name, shape, derivatives in (
        ("p2_rotational_metric_MHz", (dim, 3, 3), p2),
        ("p_rotational_cubic_MHz", (dim, 3), p),
        ("p_rotational_anticommutator_MHz", (dim, 3, 3), p),
    ):
        field = getattr(surface, name)
        matrices = np.empty((0,) + shape[1:] + (n, n), complex)
        if field is not None:
            field = field.reshape((ng,) + shape)
            matrices = np.empty(shape + (n, n), complex)
            for index in product(*(range(k) for k in shape)):
                left = derivatives[index[0]].conj().T @ (field[(slice(None),) + index][:, None] * u)
                matrices[index] = (left + left.conj().T) / 2
        extras[name.removesuffix("_MHz")] = matrices
    result = dict(linear=linear, quadratic=quadratic, distortion=distortion,
                  p2_rotational=extras["p2_rotational_metric"],
                  p_rotational_cubic=extras["p_rotational_cubic"],
                  p_rotational_anticommutator=extras["p_rotational_anticommutator"])
    forbidden = np.asarray(basis.symmetry_sectors)[:, None] != np.asarray(basis.symmetry_sectors)[None, :]
    for array in result.values():
        if array.size:
            array[..., forbidden] = 0
    return result
