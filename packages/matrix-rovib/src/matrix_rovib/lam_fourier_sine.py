"""Mixed Fourier--sine weak forms for the common LOCK rotational contraction.

Returned wavefunctions include square-root quadrature weights. Geometric
scalar terms must be supplied in the same flat-measure representation.
"""
from __future__ import annotations

from itertools import product
from types import SimpleNamespace
import math

import numpy as np
from matrix_numerics import diagonalize_hermitian

SAMPLING = "matrix.lock.fourier_sine_quadrature.v1"


def _axes(bounds, counts, quadratures, periodic, orders, *, analytic_sines=False):
    from matrix_dvr.sine_galerkin import sine_product_quadrature
    if not 1 <= len(counts) <= 4 or not (
        len(bounds) == len(quadratures) == len(periodic) == len(orders) == len(counts)
    ):
        raise ValueError("Provide matching one-to-four coordinate definitions")
    axes = []
    for wall, count, nq, cyclic, order in zip(bounds, counts, quadratures, periodic, orders, strict=True):
        if (type(count) is not int or type(nq) is not int or type(order) is not int
                or count < 1 or nq <= count or order < 1
                or len(wall) != 2 or not np.isfinite(wall).all() or wall[1] <= wall[0]):
            raise ValueError("Finite intervals and resolved positive basis/quadrature counts required")
        width = wall[1] - wall[0]
        if cyclic:
            if count % 2 != 1 or nq % order:
                raise ValueError("Use odd Fourier counts and a quadrature divisible by the symmetry order")
            modes = np.arange(-(count // 2), count // 2 + 1)
            nodes = wall[0] + np.arange(nq) * width / nq
            values = np.exp(2j * np.pi * (nodes[:, None] - wall[0]) * modes / width) / np.sqrt(nq)
            momentum = values * (2 * np.pi * modes / width)
            second = values * (2 * np.pi * modes / width)**2
            sectors = modes % order
        else:
            if order != 1:
                raise ValueError("Confined coordinates have no cyclic translation order")
            rule = sine_product_quadrature([wall], [count], [nq])
            nodes = rule["points"][:, 0]
            values, momentum = rule["values"], rule["momenta"][:, 0]
            numbers = np.arange(1, count + 1) * np.pi / width
            phase = (nodes[:, None] - wall[0]) * numbers
            normalization = np.sqrt(2 * rule["weights"] / width)[:, None]
            if analytic_sines:
                values = normalization * np.sin(phase)
                momentum = -1j * normalization * np.cos(phase) * numbers
                second = values * numbers**2
            else:
                raw = np.sqrt(2 / width) * np.sin(phase)
                raw *= np.sqrt(rule["weights"])[:, None]
                transform = np.linalg.lstsq(raw, values, rcond=None)[0]
                second = (raw * numbers**2) @ transform
            sectors = np.zeros(count, int)
        axes.append(dict(nodes=nodes, values=values, momentum=momentum,
                         second=second, sectors=sectors))
    return axes


def fourier_sine_lam_surface(*, bounds, basis_counts, quadrature_counts,
                            periodic, fields, symmetry_orders=None,
                            potential_moments_MHz=None, **surface_options):
    """Sample analytic fields; each field is an array or callable(points).

    Required fields are F_MHz, rho, R_MHz and either a sampled potential_MHz
    or the separate potential_moments_MHz tensor. All sampled fields use a
    flattened point dimension followed by their tensor dimensions.

    Each moment multiplies the potential by the product of exp(-2*pi*i*k
    * order*(q-lower)/width) on periodic axes and cos(n*pi*(q-lower)/width)
    on confined axes. Apply an integral normalization of 1/width per
    periodic axis and 2/width per confined axis, using the reference
    quadrature weights for discrete moments. Indices are ordered by
    coordinate. Each periodic axis
    stores signed k=-K,...,K with K=(basis_count-1)//order, and each
    confined axis stores n=0,...,2*basis_count. Supply the whole tensor
    in MHz, with geometric scalar terms in geometric_potential_MHz.
    The moment route uses the analytic sine normalization on the box.
    """
    from .lam_rotation import LAMRotationSurface

    counts, nq, cyclic = tuple(basis_counts), tuple(quadrature_counts), tuple(periodic)
    orders = tuple(symmetry_orders) if symmetry_orders is not None else (1,) * len(counts)
    axes = _axes(bounds, counts, nq, cyclic, orders)
    points = np.stack(np.meshgrid(*(a["nodes"] for a in axes), indexing="ij"), axis=-1).reshape(-1, len(counts))
    sampled = {}
    for name, field in fields.items():
        value = np.asarray(field(points) if callable(field) else field)
        if value.ndim < 1 or len(value) != len(points):
            raise ValueError("Every field needs one leading sample per quadrature point")
        sampled[name] = value.reshape(nq + value.shape[1:])
    if potential_moments_MHz is not None:
        if "potential_MHz" in sampled:
            raise ValueError("Supply either sampled potential_MHz or potential_moments_MHz")
        sampled["potential_MHz"] = np.zeros(nq)
    metadata = dict(surface_options.pop("metadata", {}) or {})
    metadata.update(coordinate_sampling=SAMPLING, bounds=np.asarray(bounds).tolist(),
                    basis_counts=list(counts), quadrature_counts=list(nq))
    return LAMRotationSurface(tuple(a["nodes"] for a in axes), periodic=cyclic,
                              lam_symmetry_orders=orders, metadata=metadata,
                              potential_moments_MHz=potential_moments_MHz,
                              **sampled, **surface_options)


def _validated_potential_moments(values, counts, periodic, orders):
    shape = tuple(
        2 * ((count - 1) // order) + 1 if cyclic else 2 * count + 1
        for count, cyclic, order in zip(counts, periodic, orders, strict=True)
    )
    moments = np.array(values, dtype=complex, copy=True)
    if moments.shape != shape or not np.all(np.isfinite(moments)):
        raise ValueError(f"potential_moments_MHz must be finite with shape {shape}")
    reversed_modes = tuple(slice(None, None, -1) if cyclic else slice(None) for cyclic in periodic)
    if not np.allclose(moments, moments[reversed_modes].conj(), rtol=1e-12, atol=1e-9):
        raise ValueError("Potential moments must obey conjugate symmetry under periodic index reversal")
    moments.setflags(write=False)
    return moments


def _potential_moment_block(moments, columns, counts, periodic, orders):
    """Project a real scalar onto the selected tensor-product sector."""
    shape = tuple(map(len, columns))
    indices = np.unravel_index(np.arange(math.prod(shape)), shape)
    choices = []
    for axis, (count, cyclic, order) in enumerate(zip(counts, periodic, orders, strict=True)):
        modes = columns[axis][indices[axis]]
        difference = modes[:, None] - modes
        if cyclic:
            choices.append(((difference // order + (count - 1) // order, 1.),))
        else:
            # The stored sine columns are zero-based, while sine indices start at one.
            choices.append(((abs(difference), .5), (modes[:, None] + modes + 2, -.5)))
    block = np.zeros((math.prod(shape),) * 2, complex)
    for term in product(*choices):
        index, weight = zip(*term, strict=True)
        block += math.prod(weight) * moments[index]
    return block


def _products(axes, key="values", derivative_axis=None, columns=None):
    matrices = [a[key] if i == derivative_axis else a["values"] for i, a in enumerate(axes)]
    if columns is not None:
        matrices = [matrix[:, ids] for matrix, ids in zip(matrices, columns, strict=True)]
    result = matrices[0]
    for matrix in matrices[1:]:
        result = np.kron(result, matrix)
    return result


def solve_fourier_sine_lam_basis(
    surface, *, state_count, potential, diagonalizer_backend=None, cut_product_count=None,
    include_geometric_potential=True,
):
    from .lam_rotation import LAMBasis, _lam_contraction_digest
    from .lam_fourier import _validate_translation_fields, _cut_product_projection

    metadata = surface.metadata or {}
    counts = tuple(metadata["basis_counts"])
    moments = surface.potential_moments_MHz
    if moments is not None and cut_product_count is not None:
        raise ValueError("Frozen-coordinate cut pruning requires sampled potential values")
    axes = _axes(metadata["bounds"], counts, tuple(metadata["quadrature_counts"]),
                 surface.periodic, surface.symmetry_orders, analytic_sines=moments is not None)
    for expected, supplied in zip(axes, surface.coordinates, strict=True):
        if not np.allclose(expected["nodes"], supplied, atol=1e-12, rtol=1e-12):
            raise ValueError("Surface nodes differ from the declared Fourier--sine quadrature")
    _validate_translation_fields(surface, np.asarray(potential))
    size = int(np.prod(surface.grid_shape))
    metric = surface.F_MHz.reshape(size, surface.dimension, surface.dimension)
    flat_potential = np.asarray(potential).reshape(-1, 1)
    quartic = (None if surface.lam_quartic_kinetic_MHz is None else
               surface.lam_quartic_kinetic_MHz.reshape(size, surface.dimension))
    labels = np.zeros(counts, int)
    for i, (axis, order) in enumerate(zip(axes, surface.symmetry_orders, strict=True)):
        shape = [1] * len(counts)
        shape[i] = counts[i]
        labels = labels * order + axis["sectors"].reshape(shape)
    labels = labels.ravel()
    cuts = []
    if cut_product_count is not None:
        reference = np.unravel_index(np.argmin(potential), surface.grid_shape)
        for axis, (a, order) in enumerate(zip(axes, surface.symmetry_orders, strict=True)):
            sl = tuple(slice(None) if mu == axis else index for mu, index in enumerate(reference))
            covariant = np.linalg.inv(surface.F_MHz[sl])
            f = 1 / covariant[:, axis, axis]
            v = np.asarray(potential).reshape(surface.grid_shape)[sl]
            cut_h = np.asarray(a["values"].conj().T @ (v[:, None] * a["values"]), complex)
            cut_h += a["momentum"].conj().T @ (f[:, None] * a["momentum"])
            if surface.lam_quartic_kinetic_MHz is not None:
                q4 = surface.lam_quartic_kinetic_MHz[sl][..., axis]
                cut_h += a["second"].conj().T @ (q4[:, None] * a["second"])
            energies, vectors, sectors = [], [], []
            for sector in range(order):
                ids = np.flatnonzero(a["sectors"] == sector)
                if not len(ids):
                    continue
                solved = diagonalize_hermitian(cut_h[np.ix_(ids, ids)], backend=diagonalizer_backend)
                columns = np.zeros((counts[axis], len(ids)), complex)
                columns[ids] = solved.eigenvectors
                vectors.append(columns)
                energies.extend(solved.eigenvalues)
                sectors.extend([sector] * len(ids))
            cuts.append((np.array(energies), np.array(sectors), np.column_stack(vectors)))
    eigenvalues, sector_vectors, eigenlabels, dimensions = [], [], [], []
    backends = set()
    for sector in np.unique(labels):
        ids = np.flatnonzero(labels == sector)
        projection = None
        if cut_product_count is not None and cut_product_count < len(ids):
            projection, _ = _cut_product_projection(
                SimpleNamespace(grid_shape=counts), cuts, ids, int(sector),
                surface.symmetry_orders, cut_product_count)
        residues = np.unravel_index(int(sector), surface.symmetry_orders)
        columns = tuple(np.flatnonzero(axis["sectors"] == residue)
                        for axis, residue in zip(axes, residues, strict=True))
        values = _products(axes, columns=columns)
        momenta = tuple(_products(axes, "momentum", i, columns)
                        for i in range(surface.dimension))
        # Translation validation makes the omitted inter-sector blocks exactly
        # zero. Build the weak form only in the selected primitive product.
        block = np.asarray(values.conj().T @ (flat_potential * values), complex)
        if moments is not None:
            block += _potential_moment_block(moments, columns, counts, surface.periodic,
                                             surface.symmetry_orders)
        for mu, left in enumerate(momenta):
            for nu, right in enumerate(momenta):
                block += left.conj().T @ (metric[:, mu, nu, None] * right)
        if quartic is not None:
            for mu in range(surface.dimension):
                second = _products(axes, "second", mu, columns)
                block += second.conj().T @ (quartic[:, mu, None] * second)
            del second
        block = (block + block.conj().T) / 2
        if projection is not None:
            block = projection.conj().T @ block @ projection
        solved = diagonalize_hermitian((block + block.conj().T) / 2, backend=diagonalizer_backend)
        sector_vectors.append((columns, solved.eigenvectors if projection is None else
                               projection @ solved.eigenvectors))
        eigenvalues.extend(solved.eigenvalues)
        del values, momenta, left, right, block
        eigenlabels.extend([int(sector)] * len(solved.eigenvalues))
        dimensions.append(len(ids) if projection is None else projection.shape[1])
        backends.add(solved.backend)
    if state_count > len(eigenvalues):
        raise ValueError("Pruning leaves too few states for the requested contraction")
    energies = np.array(eigenvalues)
    ordered = np.argsort(energies, kind="stable")
    edge = energies[ordered[state_count - 1]]
    kept = ordered[energies[ordered] <= edge + max(1e-6, 256 * abs(np.spacing(edge)))]
    sectors = np.array(eigenlabels)[kept]
    seen, indices = {}, []
    for sector in sectors:
        indices.append(seen.get(int(sector), 0))
        seen[int(sector)] = indices[-1] + 1
    vectors = np.empty((size, len(kept)), complex)
    first = tuple(np.empty_like(vectors) for _ in range(surface.dimension))
    second = tuple(np.empty_like(vectors) for _ in range(surface.dimension))
    offset = 0
    for columns, coefficients in sector_vectors:
        positions = np.flatnonzero((kept >= offset) & (kept < offset + coefficients.shape[1]))
        if positions.size:
            selected = coefficients[:, kept[positions] - offset]
            vectors[:, positions] = _products(axes, columns=columns) @ selected
            for mu in range(surface.dimension):
                first[mu][:, positions] = _products(axes, "momentum", mu, columns) @ selected
                second[mu][:, positions] = _products(axes, "second", mu, columns) @ selected
        offset += coefficients.shape[1]
    diagnostics = dict(assembly="translation-sector-weak-form",
                       primitive_sector_dimensions=[c.shape[0] for _, c in sector_vectors],
                       cut_product_count=cut_product_count,
                       cut_product_sector_dimensions=dimensions,
                       surface_digest=_lam_contraction_digest(surface),
                       include_geometric_potential=include_geometric_potential)
    return LAMBasis(
        energies[kept], vectors, (), None, "+".join(sorted(backends)),
        tuple(map(int, sectors)), tuple(indices), primitive_representation="fourier-sine",
        primitive_size=int(np.prod(counts)), diagnostics=diagnostics,
        quadrature_momenta=first, quadrature_second_momenta=second)


def contract_fourier_sine_lam_operators(surface, basis):
    """Weak linear/quadratic rotation operators on the same tensor quadrature."""
    from .lam_fourier import _validate_translation_fields
    from .lam_rotation import _lam_contraction_digest

    if (basis.diagnostics or {}).get("surface_digest") != _lam_contraction_digest(surface):
        raise ValueError("Fourier--sine surface changed; rebuild its contracted basis")
    _validate_translation_fields(surface, surface.potential_MHz, include_rotation=True)
    from dataclasses import replace

    labels = np.asarray(basis.symmetry_sectors)
    if len(np.unique(labels)) <= 1:
        return _contract_fourier_sine_block(surface, basis)
    result = None
    n = basis.vectors.shape[1]
    for sector in np.unique(labels):
        ids = np.flatnonzero(labels == sector)
        block_basis = replace(
            basis, energies_MHz=basis.energies_MHz[ids], vectors=np.ascontiguousarray(basis.vectors[:, ids]),
            symmetry_sectors=tuple(labels[ids]),
            sector_state_indices=tuple(np.asarray(basis.sector_state_indices)[ids]),
            quadrature_momenta=tuple(np.ascontiguousarray(p[:, ids]) for p in basis.quadrature_momenta),
            quadrature_second_momenta=tuple(np.ascontiguousarray(p[:, ids]) for p in basis.quadrature_second_momenta),
        )
        block = _contract_fourier_sine_block(surface, block_basis)
        if result is None:
            result = {name: np.zeros(values.shape[:-2] + (n, n), complex)
                      for name, values in block.items()}
        for name, values in block.items():
            result[name][..., ids[:, None], ids] = values
    return result


def _contract_fourier_sine_block(surface, basis):
    """Existing weak-form contractions on one translation sector."""
    from .lam_rotation import _project_lam_values

    u = basis.vectors
    p, p2 = basis.quadrature_momenta, basis.quadrature_second_momenta
    ng, n = u.shape
    dim = surface.dimension
    def project(acted, left=None):
        bra = basis if left is None else SimpleNamespace(
            vectors=left, spectral_space=None, spectral_coefficients=None,
            symmetry_sectors=basis.symmetry_sectors,
        )
        return _project_lam_values(bra, acted)

    f = surface.F_MHz.reshape(ng, dim, dim)
    rho = surface.rho.reshape(ng, 3, dim)
    r = surface.R_MHz.reshape(ng, 3, 3)
    linear = np.zeros((3, n, n), complex)
    quadratic = np.zeros((3, 3, n, n), complex)
    for a in range(3):
        for mu in range(dim):
            coefficient = np.sum(f[:, mu, :] * rho[:, a, :], axis=1)
            left = project(coefficient[:, None] * u, p[mu])
            linear[a] -= left + left.conj().T
        for b in range(3):
            coefficient = r[:, a, b] + np.einsum("ni,nij,nj->n", rho[:, a], f, rho[:, b])
            quadratic[a, b] = project(coefficient[:, None] * u)
    distortion = []
    for name, count in (("quartic_distortion_MHz", 5), ("sextic_distortion_MHz", 7)):
        field = getattr(surface, name)
        if field is not None:
            distortion.extend(project(v[:, None] * u) for v in field.reshape(ng, count).T)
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
                left = project(field[(slice(None),) + index][:, None] * u, derivatives[index[0]])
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
