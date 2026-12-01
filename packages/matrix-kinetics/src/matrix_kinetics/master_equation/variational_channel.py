"""One-coordinate canonical and microcanonical variational channel owners.

Only already acquired path fields and their statistical inventories enter.
No angular Monte Carlo, multifaceted dividing surface or new acquisition is
performed. Microcanonical minimization precedes the ME energy integration.
"""

import numpy as np
from .molecular_inputs import MicrocanonicalFlux
from .thermochemistry import SpeciesThermochemistry
from .capture import minimize_supplied_microcanonical_flux


def microcanonical_variational_flux(arc, surface_fluxes, *, source):
    coordinate = np.asarray(arc, float)
    fluxes = tuple(surface_fluxes)
    if (
        coordinate.ndim != 1
        or coordinate.size < 3
        or len(fluxes) != coordinate.size
        or not np.all(np.isfinite(coordinate))
        or np.any(np.diff(coordinate) <= 0)
        or not source
        or any(not isinstance(f, MicrocanonicalFlux) for f in fluxes)
    ):
        raise ValueError(
            "ordered one-dimensional path with matched surface CRPs and provenance required"
        )
    first = fluxes[0]
    if any(
        f.reference != first.reference
        or set(f.included_sectors) != set(first.included_sectors)
        or not np.array_equal(f.energy_cm, first.energy_cm)
        for f in fluxes
    ):
        raise ValueError("variational surfaces require identical energies, references and sectors")
    rows = np.stack([f.crp for f in fluxes])
    minimum, selected = minimize_supplied_microcanonical_flux(coordinate, rows)
    return MicrocanonicalFlux(
        first.energy_cm,
        minimum,
        first.reference,
        first.included_sectors,
        dict(
            owner="one-coordinate microcanonical VTST",
            source=source,
            surface_arc=coordinate.tolist(),
            minimizing_surface_indices=selected.tolist(),
            finite_path=True,
            canonical_minimization_used=False,
        ),
    )


def canonical_variational_channel(arc, surfaces, reagents, *, path_degeneracy=1.0):
    """Apply resident canonical VTST to complete transverse partition densities.

    Each surface excludes the reactive mode. Electronic energy and ZPE are
    already retained in its absolute partition density, so their explicit
    potentials passed to the existing owner are zero. Returned units are
    (cm^3/molecule)^(number of reagents - 1)/s.
    """
    from ..variational_path import canonical_variational_path_flux

    surfaces = tuple(surfaces)
    reagents = tuple(reagents)
    all_items = surfaces + reagents
    if (
        not surfaces
        or not reagents
        or any(not isinstance(s, SpeciesThermochemistry) for s in all_items)
    ):
        raise ValueError("complete transverse-surface and reagent thermochemistry required")
    first = surfaces[0]
    if any(
        s.energy_reference != first.energy_reference
        or not np.array_equal(s.temperatures_K, first.temperatures_K)
        for s in all_items
    ):
        raise ValueError("common temperatures and absolute reference required for VTST")
    result = canonical_variational_path_flux(
        arc,
        np.zeros(len(surfaces)),
        np.stack([s.log_partition_per_cm3 for s in surfaces]),
        temperatures_K=first.temperatures_K,
        log_reactant_partition=sum(s.log_partition_per_cm3 for s in reagents),
        path_degeneracy=path_degeneracy,
    )
    result.update(
        reagent_count=len(reagents),
        concentration_unit="molecule/cm^3",
        source_owner="matrix_kinetics.variational_path",
        electronic_and_zpe_origin="included once in absolute partition densities",
    )
    return result
