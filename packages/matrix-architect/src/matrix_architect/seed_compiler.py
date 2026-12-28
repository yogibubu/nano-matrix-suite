"""Compile transferable diagonal ZAFF seed fields and full-fit priors."""

from __future__ import annotations


from collections import Counter, deque
from copy import deepcopy
from functools import lru_cache
from itertools import combinations, permutations, product
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from matrix_zaff.radial import inverse_power_stretch_from_morse_prior

from matrix_chem import perceive_proton_transfer_bridges, prepare_hydrogen_bond_recognition
from matrix_chem.topology.elements import atomic_number
from matrix_core import (
    ElectronicObservableCompleteness,
    ElectronicObservableKind,
    ElectronicObservableOwner,
    ElectronicObservableProvenance,
)
from matrix_zaff.charge_response import (
    ChargeResponseSite,
)
from matrix_zaff.bonded import automatic_compact_support_radii
from matrix_zaff.nonbonded import (
    BOHR_TO_ANGSTROM,
)
from matrix_zaff.polarization import ANGSTROM3_TO_BOHR3
from matrix_zaff.synthon_nonbonded import descriptors_from_atomic_synthons
from matrix_zaff.synthon_torsion import (
    compile_gfnff_synthon_torsion,
    synthon_type_key,
)
from matrix_zaff.seed_runtime import (
    ZAFF_FAST_RIGID_TORSIONAL_ZOOM,
    ZAFF_SEED_MODEL_SCHEMA,
    ZaffSeedCoverageError,
)
from matrix_zaff.periodic_parameters import zaff_periodic_element_prior

from .gaff import (
    GaffParameterSet,
    assign_initial_gaff_types,
    default_gaff_parameter_path,
)
from .mm3_morse import load_mm3_morse_catalog


ZAFF_SEED_PRIOR_SCHEMA = "matrix.zaff.full_fit_priors.v1"
KCAL_MOL_TO_HARTREE = 1.0 / 627.5094740631
_SYNTHON_DONOR_KERNEL_EXPONENT = 2.0
_ZAFF0_LOCAL_REFIT_ENV = "MATRIX_ZAFF0_LOCAL_REFIT_FILE"

_RING_CONTEXT_TYPES = {
    3: {
        "c3": "cx", "c2": "cu", "n": "ni", "n3": "np",
        "n4": "nk", "os": "op",
    },
    4: {
        "c3": "cy", "c2": "cv", "n": "nj", "n3": "nq",
        "n4": "nl", "os": "oq",
    },
}


def _smooth_bond_order_scale(
    knots: Sequence[Sequence[float]], central_bond_order: float
) -> float:
    """Evaluate a C1-continuous scale interpolated over bond order.

    Each interval uses the cubic smoothstep ``3 t**2 - 2 t**3``.  Thus both
    the scale and its first derivative are continuous at the chemically
    meaningful single, delocalized, and multiple-bond anchors.
    """

    points = tuple((float(item[0]), float(item[1])) for item in knots)
    if len(points) < 2 or any(
        not (math.isfinite(order) and math.isfinite(scale))
        for order, scale in points
    ):
        raise ValueError("ZAFF0 torsion bond-order scale needs finite knots")
    if any(right[0] <= left[0] for left, right in zip(points, points[1:])):
        raise ValueError("ZAFF0 torsion bond-order knots must increase")
    order = float(central_bond_order)
    if order <= points[0][0]:
        return points[0][1]
    if order >= points[-1][0]:
        return points[-1][1]
    for (left_order, left_scale), (right_order, right_scale) in zip(
        points, points[1:]
    ):
        if order <= right_order:
            fraction = (order - left_order) / (right_order - left_order)
            weight = fraction * fraction * (3.0 - 2.0 * fraction)
            return left_scale + weight * (right_scale - left_scale)
    raise AssertionError("unreachable bond-order interpolation branch")


def _torsion_bond_order_scale(
    curves: Mapping[str, Any],
    central_bond_order: float,
    *,
    periodicity: int,
    ring_size: int,
) -> float:
    """Resolve and evaluate the most specific continuous bond-order curve."""

    keys = (
        f"n{int(periodicity)}|ring{int(ring_size)}",
        f"ring{int(ring_size)}",
        f"n{int(periodicity)}",
        "default",
    )
    for key in keys:
        if key in curves:
            return _smooth_bond_order_scale(curves[key], central_bond_order)
    return 1.0


def compile_zaff_seed_model(
    atoms: Sequence[str],
    coordinates_angstrom: np.ndarray,
    cm5_charges: Sequence[float] | None = None,
    *,
    mayer_bond_orders: Mapping[tuple[int, int], float] | None = None,
    gaff_path: Path | str | None = None,
    charge_source: str = "APOC CM5 full molecule",
    bond_order_source: str = "APOC Mayer full molecule",
    charge_owner: ElectronicObservableOwner | str = ElectronicObservableOwner.APOC,
    bond_order_owner: ElectronicObservableOwner | str = ElectronicObservableOwner.APOC,
    fragment_provenance: Sequence[Mapping[str, Any]] = (),
    charge: int = 0,
    local_electrostatics_policy: str = "REFIT_LOCAL_TERMS",
    periodic_local_reference_angstrom: np.ndarray | None = None,
    periodic_local_reference_source: str = "ORACLE periodic local prior",
    periodic_bond_prior: str = "canonical",
    periodic_angle_prior: str = "canonical",
    torsion_construction_policy: str = "oracle-chemical",
) -> dict[str, Any]:
    """Compile the initial hydrocarbon/amino-acid/sugar diagonal field.

    Stretches come from continuous MM3-to-Morse synthon interpolation, angles
    from an official GAFF/GAFF2 parameter file, and torsions from the GFN-FF
    construction compiled onto immutable four-synthon keys. Each GAFF 12-6
    pair is transformed to the ZAFF Exp-PE modified-Morse polynomial while
    preserving its minimum, well depth and curvature.
    """

    if torsion_construction_policy not in {"oracle-chemical", "gfnff-neutral"}:
        raise ValueError("unknown torsion construction policy")
    if periodic_angle_prior not in {"canonical", "gfnff680"}:
        raise ValueError("periodic angle prior must be canonical or gfnff680")
    if periodic_angle_prior == "gfnff680" and periodic_local_reference_angstrom is not None:
        raise ValueError("select one periodic angle reference source before compilation")
    periodic_bond_prior = str(periodic_bond_prior).strip().lower()
    if periodic_bond_prior not in {"canonical", "gfnff680"}:
        raise ValueError("periodic bond prior must be canonical or gfnff680")
    if periodic_bond_prior == "gfnff680" and periodic_local_reference_angstrom is not None:
        raise ValueError("select one periodic reference source before compilation")
    symbols = tuple(str(value) for value in atoms)
    xyz = np.asarray(coordinates_angstrom, dtype=float)
    if not symbols or xyz.shape != (len(symbols), 3) or np.any(~np.isfinite(xyz)):
        raise ValueError("ZAFF seed geometry must have shape (natoms, 3)")
    numbers = tuple(int(atomic_number(symbol) or 0) for symbol in symbols)
    if any(number <= 0 for number in numbers):
        raise ZaffSeedCoverageError("ZAFF seed geometry contains an unknown element")
    periodic_reference = (
        xyz
        if periodic_local_reference_angstrom is None
        else np.asarray(periodic_local_reference_angstrom, dtype=float)
    )
    if periodic_reference.shape != xyz.shape or np.any(~np.isfinite(periodic_reference)):
        raise ValueError("periodic local reference must match the ZAFF seed geometry")
    periodic_reference_source = str(periodic_local_reference_source).strip()
    if not periodic_reference_source:
        raise ValueError("periodic local reference source cannot be empty")
    local_electrostatics_policy = str(local_electrostatics_policy).strip().upper()
    if local_electrostatics_policy not in {
        "REFIT_LOCAL_TERMS",
        "EXCLUDE_1_2_1_3",
    }:
        raise ValueError(
            "local electrostatics policy must be REFIT_LOCAL_TERMS or EXCLUDE_1_2_1_3"
        )
    parameter_path = Path(gaff_path) if gaff_path is not None else default_gaff_parameter_path()
    if parameter_path is None:
        raise ZaffSeedCoverageError(
            "the MATRIX installation lacks its resident GAFF2 parameter catalogue"
        )
    gaff = GaffParameterSet.from_file(parameter_path)
    resident_gaff = default_gaff_parameter_path()
    local_refit = (
        _load_zaff0_local_refit()
        if resident_gaff is not None
        and parameter_path.resolve() == Path(resident_gaff).resolve()
        else {}
    )
    bond_curvature_scale = float(local_refit.get("bond_curvature_scale", 1.0))
    if not 0.75 <= bond_curvature_scale <= 2.25:
        raise ValueError("ZAFF0 bond-curvature scale is outside the certified domain")
    bond_curvature_scale_knots = local_refit.get("bond_curvature_scale_knots", ())
    if bond_curvature_scale_knots:
        if not isinstance(bond_curvature_scale_knots, Sequence):
            raise ValueError("ZAFF0 bond-curvature knots must be a sequence")
        for _, scale in bond_curvature_scale_knots:
            if not 0.50 <= float(scale) <= 3.00:
                raise ValueError("ZAFF0 bond-curvature knot is outside the certified domain")
        _smooth_bond_order_scale(bond_curvature_scale_knots, 1.0)
    bond_curvature_element_pair_scales = dict(
        local_refit.get("bond_curvature_element_pair_scales", {})
    )
    if any(
        not 0.50 <= float(scale) <= 3.00
        for scale in bond_curvature_element_pair_scales.values()
    ):
        raise ValueError("ZAFF0 element-pair bond-curvature scale is outside the certified domain")
    angle_curvature_scale = float(local_refit.get("angle_curvature_scale", 1.0))
    if not 0.50 <= angle_curvature_scale <= 8.0:
        raise ValueError("ZAFF0 angle-curvature scale is outside the certified domain")
    angle_curvature_scale_knots = local_refit.get("angle_curvature_scale_knots", ())
    if angle_curvature_scale_knots:
        if not isinstance(angle_curvature_scale_knots, Sequence):
            raise ValueError("ZAFF0 angle-curvature knots must be a sequence")
        for _, scale in angle_curvature_scale_knots:
            if not 0.25 <= float(scale) <= 8.00:
                raise ValueError("ZAFF0 angle-curvature knot is outside the certified domain")
        _smooth_bond_order_scale(angle_curvature_scale_knots, 2.0)
    angle_curvature_center_element_scales = dict(
        local_refit.get("angle_curvature_center_element_scales", {})
    )
    angle_curvature_element_triplet_scales = dict(
        local_refit.get("angle_curvature_element_triplet_scales", {})
    )
    linear_bend_curvature_scale = float(
        local_refit.get("linear_bend_curvature_scale", 1.0)
    )
    if any(
        not 0.25 <= float(scale) <= 8.00
        for scale in angle_curvature_center_element_scales.values()
    ):
        raise ValueError(
            "ZAFF0 center-element angle-curvature scale is outside the certified domain"
        )
    if any(
        not 0.25 <= float(scale) <= 8.00
        for scale in angle_curvature_element_triplet_scales.values()
    ):
        raise ValueError(
            "ZAFF0 element-triplet angle-curvature scale is outside the certified domain"
        )
    if not 0.25 <= linear_bend_curvature_scale <= 64.0:
        raise ValueError("ZAFF0 linear-bend curvature scale is outside the certified domain")

    candidate_charges = (
        {}
        if cm5_charges is None
        else {
            index: float(value)
            for index, value in enumerate(_validated_atomic_charges(cm5_charges, len(symbols)))
        }
    )
    candidate_orders = {
        tuple(sorted((int(left), int(right)))): float(value)
        for (left, right), value in dict(mayer_bond_orders or {}).items()
    }
    # ORACLE is the mandatory chemical background of every ZAFF0 build.
    # ARCHITECT consumes its interaction/covalent split and never performs a
    # second, private perception from Cartesian geometry.
    from matrix_oracle import build_zaff0_background

    oracle_background = build_zaff0_background(
        xyz,
        numbers,
        external_charges=candidate_charges,
        bond_order_overrides=candidate_orders,
        charge_source=str(charge_source),
        bond_order_source=str(bond_order_source),
    )
    graph = oracle_background.valence_graph
    rings = oracle_background.rings
    synthons = oracle_background.synthons
    aromaticity = oracle_background.aromaticity
    charges = np.asarray(
        [float(synthons.charge(index)) for index in range(len(symbols))],
        dtype=float,
    )
    if cm5_charges is None:
        charge_scale = float(local_refit.get("electronegativity_charge_scale", 1.0))
        if not 0.50 <= charge_scale <= 3.0:
            raise ValueError("ZAFF0 electronegativity charge scale is outside the certified domain")
        mean_charge = float(np.mean(charges))
        charges = mean_charge + charge_scale * (charges - mean_charge)
    realized_charge_source = str(synthons._charge_source)
    realized_bond_order_source = str(synthons._bond_order_source)
    external_charge_level = bool(getattr(synthons, "_external_charges", None))
    external_bond_order_level = bool(getattr(synthons, "_external_bond_orders", None))
    external_population_level = external_charge_level and external_bond_order_level
    charge_provenance = ElectronicObservableProvenance(
        owner=(ElectronicObservableOwner(charge_owner) if external_charge_level
               else ElectronicObservableOwner.ORACLE),
        observable=(ElectronicObservableKind.CM5 if external_charge_level
                    else ElectronicObservableKind.ELECTRONEGATIVITY_ESTIMATE),
        completeness=(ElectronicObservableCompleteness.COMPLETE if external_charge_level
                      else ElectronicObservableCompleteness.FALLBACK_COMPLETE),
        source=realized_charge_source,
    )
    bond_order_provenance = ElectronicObservableProvenance(
        owner=(ElectronicObservableOwner(bond_order_owner) if external_bond_order_level
               else ElectronicObservableOwner.ORACLE),
        observable=(ElectronicObservableKind.MAYER if external_bond_order_level
                    else ElectronicObservableKind.PAULING_ESTIMATE),
        completeness=(ElectronicObservableCompleteness.COMPLETE if external_bond_order_level
                      else ElectronicObservableCompleteness.FALLBACK_COMPLETE),
        source=realized_bond_order_source,
    )
    cm5_mayer_level = (
        external_population_level
        and "CM5" in realized_charge_source.upper()
        and "MAYER" in realized_bond_order_source.upper()
    )
    ring_coordinate_records, atom_ring_coordinates = _direct_charm_ring_coordinates(
        rings,
        xyz,
    )
    atom_types = assign_initial_gaff_types(
        numbers,
        graph,
        synthons,
        aromaticity,
        allow_periodic_fallback=True,
    )
    atom_type_mixtures = tuple(
        _gaff_synthon_type_mixture(
            gaff,
            int(numbers[index]),
            float(len(graph.adjacency[index])),
            sum(
                float(synthons.bond_order_total_pi(index, neighbor))
                for neighbor in graph.adjacency[index]
            ),
            float(charges[index]),
        )
        for index in range(len(symbols))
    )
    zero_charge_atoms: tuple[int, ...] = ()
    if cm5_charges is None:
        # ORACLE may infer electronegativity charges only inside the certified
        # local electrostatic library.  A periodic-table local-force fallback
        # does not, by itself, license an electrostatic parameter.  Uncovered
        # atoms are therefore neutral and the declared molecular charge is
        # distributed only over covered atoms.  Explicit CM5 data bypass this
        # rule and are retained verbatim.
        zero_charge_atoms = tuple(
            index for index, mixture in enumerate(atom_type_mixtures) if not mixture
        )
        if zero_charge_atoms:
            charges = charges.copy()
            charges[np.asarray(zero_charge_atoms, dtype=int)] = 0.0
            covered = np.asarray(
                [index for index in range(len(symbols)) if index not in zero_charge_atoms],
                dtype=int,
            )
            if covered.size:
                charges[covered] += (float(charge) - float(np.sum(charges))) / covered.size
            elif abs(float(charge)) > 1.0e-12:
                raise ZaffSeedCoverageError(
                    "a charged all-periodic fallback requires explicit CM5 charges"
                )
    synthon_descriptors = descriptors_from_atomic_synthons(
        synthons,
        intrinsic_cm5_charges_e=charges,
    )
    synthon_type_keys = tuple(synthon_type_key(item) for item in synthon_descriptors)
    # Interaction bonds retain radial metal--donor support.  Valence angles,
    # torsions, typing, and synthons use the covalent graph supplied by ORACLE.
    bonds = tuple(
        tuple(sorted(map(int, pair)))
        for pair in oracle_background.interaction_bonds
    )
    angles = _valence_angles(graph)
    torsions = tuple(
        atoms4
        for atoms4 in _valence_torsions(graph, xyz)
        # A rotation around a triple bond is not a torsional degree of freedom.
        # This chemical gate also makes compilation invariant to tiny numerical
        # departures from linearity in different representations of the same
        # fragment (for example, a monomer and that monomer inside a dimer).
        if float(synthons.bond_order(atoms4[1], atoms4[2])) < 2.20
        # The scalar dihedral is absent when either flank is an sp center.
        # Use the local bond-order pattern as well as the supplied geometry:
        # an approximate input structure need not yet be exactly linear.
        and not _torsion_has_sp_flank(numbers, synthons, graph, atoms4)
        # A scalar dihedral is likewise undefined when either flanking angle
        # is linear.  Such motion belongs to the two-component linear bend;
        # retaining a Fourier torsion would introduce an orientation-dependent
        # singular force near cumulenes and other linear fragments.
        and not _torsion_has_linear_flank(xyz, atoms4)
    )
    torsion_central_multiplicity = Counter(
        tuple(sorted((int(atoms4[1]), int(atoms4[2])))) for atoms4 in torsions
    )
    morse_catalog = load_mm3_morse_catalog()
    bond_records: list[dict[str, Any]] = []
    angle_records: list[dict[str, Any]] = []
    ring_angle_corrections: list[dict[str, Any]] = []
    torsion_records: list[dict[str, Any]] = []
    out_of_plane_records = _compile_zaff0_out_of_plane_terms(
        gaff,
        numbers,
        atom_types,
        graph,
        synthons,
        xyz,
        global_scale=float(local_refit.get("out_of_plane_curvature_scale", 1.0)),
    )
    torsion_global_scale = float(local_refit.get("torsion_global_scale", 1.0))
    if not 0.10 <= torsion_global_scale <= 6.0:
        raise ValueError("ZAFF0 torsion scale is outside the certified domain")
    torsion_term_scales = local_refit.get(
        "torsion_central_pair_periodicity_scales", {}
    )
    torsion_bond_order_curves = local_refit.get("torsion_bond_order_scale_knots", {})
    torsion_phase_by_type = local_refit.get("torsion_phase_by_type_radian", {})
    torsion_fourier_by_type = local_refit.get("torsion_fourier_by_type_hartree", {})
    torsion_reference_phase_gauge = bool(
        local_refit.get("torsion_reference_phase_gauge", False)
    )
    if not isinstance(torsion_term_scales, Mapping):
        raise ValueError("ZAFF0 torsion term scales must be a mapping")
    if not isinstance(torsion_bond_order_curves, Mapping):
        raise ValueError("ZAFF0 torsion bond-order curves must be a mapping")
    for key, knots in torsion_bond_order_curves.items():
        if not isinstance(key, str) or not isinstance(knots, Sequence):
            raise ValueError("invalid ZAFF0 torsion bond-order curve")
        for _, scale in knots:
            if not 0.0 <= float(scale) <= 6.0:
                raise ValueError("ZAFF0 torsion bond-order scale is outside the certified domain")
        _smooth_bond_order_scale(knots, 1.0)
    for key, value in torsion_term_scales.items():
        if not isinstance(key, str) or not math.isfinite(float(value)):
            raise ValueError("invalid ZAFF0 torsion term scale")
        if not -4.0 <= float(value) <= 4.0:
            raise ValueError("ZAFF0 torsion term scale is outside the certified domain")
    if not isinstance(torsion_phase_by_type, Mapping) or any(
        not isinstance(key, str) or not math.isfinite(float(value))
        for key, value in dict(torsion_phase_by_type).items()
    ):
        raise ValueError("ZAFF0 torsion phase table is invalid")
    if not isinstance(torsion_fourier_by_type, Mapping):
        raise ValueError("ZAFF0 typed Fourier table is invalid")
    for key, record in dict(torsion_fourier_by_type).items():
        if (
            not isinstance(key, str)
            or not isinstance(record, Mapping)
            or not all(
                math.isfinite(float(record[name]))
                for name in ("cosine", "sine")
            )
        ):
            raise ValueError("ZAFF0 typed Fourier coefficient is invalid")
    for left, right in bonds:
        distance = float(np.linalg.norm(xyz[left] - xyz[right]))
        bond_order = max(float(synthons.bond_order(left, right)), 0.20)
        curvature_element_key = "-".join(
            f"Z{value}" for value in sorted((int(numbers[left]), int(numbers[right])))
        )
        local_bond_curvature_scale = (
            bond_curvature_scale
            * (
                _smooth_bond_order_scale(bond_curvature_scale_knots, bond_order)
                if bond_curvature_scale_knots
                else 1.0
            )
            * float(bond_curvature_element_pair_scales.get(curvature_element_key, 1.0))
        )
        local_bond_alpha_scale = math.sqrt(local_bond_curvature_scale)
        element_key = "-".join(
            f"Z{value}" for value in sorted((int(numbers[left]), int(numbers[right])))
        )
        element_r0_correction = float(
            local_refit.get("bond_element_r0_corrections_angstrom", {}).get(
                element_key, 0.0
            )
        )
        assigned_type_key = "|".join(sorted((str(atom_types[left]), str(atom_types[right]))))
        assigned_type_r0_correction = float(
            local_refit.get(
                "bond_assigned_type_r0_corrections_angstrom", {}
            ).get(assigned_type_key, 0.0)
        )
        bond_ring_indices = tuple(
            rings.bond_to_rings.get(tuple(sorted((left, right))), ())
        )
        smallest_bond_ring = min(
            (len(rings.rings[index].atoms) for index in bond_ring_indices),
            default=0,
        )
        maximum_atom_ring_membership = max(
            len(rings.atom_to_rings.get(int(left), ())),
            len(rings.atom_to_rings.get(int(right), ())),
        )
        shared_ring_key = (
            f"{assigned_type_key}|ring{smallest_bond_ring}|"
            f"bond{len(bond_ring_indices)}|atom{maximum_atom_ring_membership}"
        )
        shared_ring_r0_correction = float(np.clip(
            local_refit.get(
                "bond_shared_ring_r0_corrections_angstrom", {}
            ).get(shared_ring_key, 0.0),
            -0.25,
            0.25,
        ))
        ring_context_r0_correction = float(np.clip(
            local_refit.get(
                "bond_ring_context_r0_corrections_angstrom", {}
            ).get(shared_ring_key, 0.0),
            -0.08,
            0.08,
        ))
        hierarchical_r0_correction = (
            element_r0_correction
            + assigned_type_r0_correction
            + shared_ring_r0_correction
            + ring_context_r0_correction
        )
        try:
            prior = morse_catalog.interpolate_from_synthons(
                synthons, numbers, left, right, distance
            )
        except ValueError:
            if periodic_bond_prior == "gfnff680":
                bond_records.append(_gfnff_periodic_bond_record(
                    numbers, synthons, left, right, distance, charges=charges,
                ))
                continue
            periodic_distance = float(
                np.linalg.norm(periodic_reference[left] - periodic_reference[right])
            )
            record = _periodic_morse_bond_record(
                numbers, synthons, left, right, periodic_distance
            )
            if periodic_local_reference_angstrom is not None:
                record["source"] = (
                    "ZAFF_INVERSE_POWER_STRETCH_FROM_"
                    + periodic_reference_source.replace(" ", "_").upper()
                )
            record["r0_angstrom"] = (
                float(record["r0_angstrom"]) + hierarchical_r0_correction
            )
            record["alpha_per_angstrom"] = (
                float(record["alpha_per_angstrom"]) * local_bond_alpha_scale
            )
            record["exponent"] = float(record["alpha_per_angstrom"]) * float(
                record["r0_angstrom"]
            )
            record["initial_curvature_hartree_per_angstrom2"] = (
                float(record["initial_curvature_hartree_per_angstrom2"])
                * local_bond_curvature_scale
            )
            record["bond_order"] = bond_order
            bond_records.append(record)
        else:
            r0_correction = float(np.clip(_mixture_refit_correction(
                local_refit.get("bond_r0_corrections_angstrom", {}),
                (atom_type_mixtures[left], atom_type_mixtures[right]),
            ) + hierarchical_r0_correction, -0.08, 0.08))
            # A periodic local provider supplies the complete molecular
            # equilibrium chart, not only values for element pairs absent
            # from the light-element catalogue.  Mixing provider Fe--C values
            # with unrelated free-molecule C--C/C--H minima destroys the
            # internal consistency of coordinated ligands.
            r0 = (
                float(np.linalg.norm(periodic_reference[left] - periodic_reference[right]))
                if periodic_local_reference_angstrom is not None
                else prior.r0_angstrom + r0_correction
            )
            bond_records.append(
                {
                    "atoms": [left, right],
                    "functional_form": "INVERSE_POWER_STRETCH",
                    "d_e_hartree": prior.d_e_hartree,
                    "r0_angstrom": r0,
                    "equilibrium_center_source": "TRANSFERABLE_LIBRARY",
                    # For De[1-(r0/r)^p]^2, p=alpha*r0 preserves the
                    # Morse curvature 2 De alpha^2 while adding the required
                    # repulsive short-range wall and retaining De at infinity.
                    "exponent": prior.alpha_per_angstrom * local_bond_alpha_scale
                    * r0,
                    "alpha_per_angstrom": (
                        prior.alpha_per_angstrom * local_bond_alpha_scale
                    ),
                    "initial_curvature_hartree_per_angstrom2": (
                        prior.harmonic_curvature_hartree_per_angstrom2
                        * local_bond_curvature_scale
                    ),
                    "bond_order": bond_order,
                    "curvature_scale": local_bond_curvature_scale,
                    "curvature_element_pair": curvature_element_key,
                    "source": (
                        "ZAFF_INVERSE_POWER_STRETCH_FROM_"
                        + periodic_reference_source.replace(" ", "_").upper()
                        if periodic_local_reference_angstrom is not None
                        else prior.source
                    ),
                    "uncertainty_class": "CLASS_SPECIFIC_INTERPOLATION",
                    "synthon_contributors": [
                        {
                            "types": [item.type_i, item.type_j],
                            "labels": [item.label_i, item.label_j],
                            "weight": item.weight,
                            "descriptor_distance": item.descriptor_distance,
                        }
                        for item in prior.contributions
                    ],
                }
            )
    for atoms3 in angles:
        types = tuple(atom_types[index] for index in atoms3)
        if periodic_angle_prior == "gfnff680":
            from matrix_zaff.coordination_angles import compile_donor_coordination_angle
            from matrix_chem.topology.metals import is_metal_atomic_number
            center = atoms3[1]
            donor_angle = compile_donor_coordination_angle(
                numbers, atoms3, graph.adjacency[center],
                donor_pi_occupancy=sum(
                    float(synthons.bond_order_total_pi(center, neighbor))
                    for neighbor in graph.adjacency[center]
                    if not is_metal_atomic_number(int(numbers[neighbor]))))
            if donor_angle is not None:
                angle_records.append({**donor_angle, "types": list(types)})
                continue

        curvature_center_key = f"Z{int(numbers[int(atoms3[1])])}"
        terminal_elements = sorted((numbers[atoms3[0]], numbers[atoms3[2]]))
        element_angle_key = (
            f"Z{terminal_elements[0]}|Z{numbers[atoms3[1]]}|"
            f"Z{terminal_elements[1]}"
        )
        angle_bond_order_sum = max(
            float(synthons.bond_order(atoms3[0], atoms3[1])), 0.20
        ) + max(float(synthons.bond_order(atoms3[1], atoms3[2])), 0.20)
        local_angle_curvature_scale = (
            angle_curvature_scale
            * (
                _smooth_bond_order_scale(
                    angle_curvature_scale_knots, angle_bond_order_sum
                )
                if angle_curvature_scale_knots
                else 1.0
            )
            * float(angle_curvature_center_element_scales.get(curvature_center_key, 1.0))
            * float(angle_curvature_element_triplet_scales.get(element_angle_key, 1.0))
        )
        reference_angle = _cartesian_angle_radian(xyz, *atoms3)
        linear_start = math.radians(168.0)
        linear_full = math.radians(178.0)
        linear_fraction = float(np.clip(
            (reference_angle - linear_start) / (linear_full - linear_start),
            0.0,
            1.0,
        ))
        linear_weight = linear_fraction**2 * (3.0 - 2.0 * linear_fraction)
        if rings.atom_to_rings.get(int(atoms3[1]), ()):
            linear_weight = 0.0
        is_linear_bend = bool(linear_weight >= 1.0 - 1.0e-12)
        local_angle_curvature_scale *= 1.0 + linear_weight * (
            linear_bend_curvature_scale - 1.0
        )
        angle_paths = _smallest_angle_cycle_paths(graph, atoms3, maximum_size=6)
        angle_ring_size = len(angle_paths[0]) + 1 if angle_paths else 0
        environment_features = _angle_environment_features(
            numbers,
            charges,
            synthons,
            graph,
            atoms3,
            ring_size=angle_ring_size,
            ring_path_count=len(angle_paths),
        )
        environment_correction = _angle_environment_correction(
            local_refit.get("angle_environment_response_radian", {}),
            str(types[1]),
            environment_features,
            center_mixture=atom_type_mixtures[int(atoms3[1])],
            angle_mixtures=tuple(
                atom_type_mixtures[int(index)] for index in atoms3
            ),
        )
        theta_correction = float(np.clip(_mixture_refit_correction(
            local_refit.get("angle_theta0_corrections_radian", {}),
            tuple(atom_type_mixtures[index] for index in atoms3),
        ), -math.radians(5.0), math.radians(5.0)))
        terminal_types = sorted((str(types[0]), str(types[2])))
        assigned_angle_key = (
            f"{terminal_types[0]}|{types[1]}|{terminal_types[1]}"
        )
        angle_ring_context_key = (
            f"{assigned_angle_key}|ring{angle_ring_size}|paths{len(angle_paths)}|"
            f"center{len(rings.atom_to_rings.get(int(atoms3[1]), ())) }"
        )
        assigned_theta0_override = local_refit.get(
            "angle_assigned_type_theta0_overrides_radian", {}
        ).get(assigned_angle_key)
        if assigned_theta0_override is not None:
            assigned_theta0_override = float(assigned_theta0_override)
            if not 0.0 < assigned_theta0_override <= math.pi:
                raise ValueError("ZAFF0 assigned angle override is outside (0, pi]")
        theta_correction += float(np.clip(
            local_refit.get(
                "angle_element_theta0_corrections_radian", {}
            ).get(element_angle_key, 0.0),
            # Element triplets are the transferable fallback for sparse
            # heteroatom classes absent from GAFF.  Their effective bare
            # angle may need to compensate sizeable all-pair Gaussian and
            # Exp-PE forces (notably H--O--H and H--O--F), so the narrower
            # residual-fit bound used for well-sampled organic types is
            # inappropriate here.
            -math.radians(25.0),
            math.radians(25.0),
        ))
        theta_correction += environment_correction
        theta_correction += float(np.clip(
            local_refit.get(
                "angle_assigned_type_theta0_corrections_radian", {}
            ).get(assigned_angle_key, 0.0),
            -math.radians(5.0),
            math.radians(5.0),
        ))
        if angle_ring_size:
            theta_correction += float(np.clip(
                local_refit.get(
                    "angle_ring_context_theta0_corrections_radian", {}
                ).get(angle_ring_context_key, 0.0),
                -math.radians(5.0),
                math.radians(5.0),
            ))
        parameter = None
        try:
            parameter, contributors = _interpolate_gaff_angle(
                gaff, tuple(atom_type_mixtures[index] for index in atoms3)
            )
        except (KeyError, ValueError):
            if periodic_angle_prior == "gfnff680":
                center = atoms3[1]
                domains = max(int(round(float(synthons.electron_domains(center)))),
                              len(graph.adjacency[center]))
                theta0 = math.radians(float(synthons.theta_ref(domains)))
                angle_records.append(_gfnff_periodic_angle_record(
                    numbers, synthons, xyz, atoms3, types, theta0, charges=charges))
                continue

            periodic_theta = (
                None
                if periodic_local_reference_angstrom is None
                else _cartesian_angle_radian(periodic_reference, *atoms3)
            )
            record = _periodic_angle_record(
                    numbers,
                    synthons,
                    xyz,
                    atoms3,
                    types,
                    coordination_number=len(graph.adjacency[int(atoms3[1])]),
                curvature_scale=local_angle_curvature_scale,
                    theta_correction_radian=(
                        0.0
                        if periodic_local_reference_angstrom is not None
                        else theta_correction
                    ),
                    environment_features=environment_features,
                    theta0_override_radian=periodic_theta,
                    local_reference_source=periodic_reference_source,
                )
            if periodic_local_reference_angstrom is None:
                center = int(atoms3[1])
                coordination_number = len(graph.adjacency[center])
                electron_domains = max(
                    int(round(float(synthons.electron_domains(center)))),
                    coordination_number,
                )
                assigned_prior = _admissible_angle_prior(
                    float(record["theta0_radian"]),
                    linear_center=(
                        _is_linear_sp_center(numbers, synthons, graph, center)
                        and not rings.atom_to_rings.get(center, ())
                    ),
                    electron_domains=electron_domains,
                    coordination_number=coordination_number,
                    theta_reference_radian=math.radians(
                        float(synthons.theta_ref(electron_domains))
                    ),
                )
                if assigned_prior is not None:
                    record["theta0_radian"] = float(assigned_prior)
            if assigned_theta0_override is not None:
                record["theta0_radian"] = assigned_theta0_override
            record["linear_bend"] = is_linear_bend
            angle_records.append(record)
        else:
            if float(parameter.equilibrium_degrees) >= 175.0:
                # A linear center is a fixed point of the rotationally
                # invariant bend coordinate.  Residual fits must not create
                # an orientation-dependent bent minimum.
                theta_correction = 0.0
            theta0 = (
                _cartesian_angle_radian(periodic_reference, *atoms3)
                if periodic_local_reference_angstrom is not None
                else math.radians(parameter.equilibrium_degrees) + theta_correction
            )
            center = int(atoms3[1])
            coordination_number = len(graph.adjacency[center])
            electron_domains = max(
                int(round(float(synthons.electron_domains(center)))),
                coordination_number,
            )
            assigned_prior = _admissible_angle_prior(
                theta0,
                # A scalar ring angle cannot be a free linear sp coordinate.
                # Bond-order asymmetry in strained or conjugated rings may
                # otherwise mimic the local alkyne signature.
                linear_center=(
                    _is_linear_sp_center(numbers, synthons, graph, center)
                    and not rings.atom_to_rings.get(center, ())
                ),
                electron_domains=electron_domains,
                coordination_number=coordination_number,
                theta_reference_radian=math.radians(
                    float(synthons.theta_ref(electron_domains))
                ),
            )
            if assigned_prior is not None:
                # Descriptor interpolation is normally preferable to a hard
                # type.  A gross conflict means that the compact descriptor
                # has confused distinct hybridizations with the same degree
                # (notably cumulene sp2 and alkyne sp centers).  The ORACLE
                # bond-order-aware assignment then supplies the physically
                # admissible center without introducing a molecule exception.
                theta0 = assigned_prior
            if assigned_theta0_override is not None:
                theta0 = assigned_theta0_override
            angle_records.append(
                {
                    "atoms": list(atoms3),
                    "types": list(types),
                    "k_hartree_per_radian2": (
                        parameter.force_constant_kcal_per_mol_radian2 * KCAL_MOL_TO_HARTREE
                        * local_angle_curvature_scale
                    ),
                    "theta0_radian": theta0,
                    "equilibrium_center_source": "TRANSFERABLE_LIBRARY",
                    "environment_features": list(environment_features),
                    "bond_order_sum": angle_bond_order_sum,
                    "curvature_scale": local_angle_curvature_scale,
                    "curvature_center_element": curvature_center_key,
                    "curvature_element_triplet": element_angle_key,
                    "linear_bend": is_linear_bend,
                    "radial_factors": [
                        _radial_factor_record(synthons, xyz, atoms3[0], atoms3[1]),
                        _radial_factor_record(synthons, xyz, atoms3[1], atoms3[2]),
                    ],
                    "source": (
                        f"{gaff.banner}; force constant and equilibrium angle from "
                        "continuous donor interpolation"
                    ),
                    "uncertainty_class": "CLASS_SPECIFIC_INTERPOLATION",
                    "synthon_contributors": contributors,
                }
            )
        if parameter is None:
            continue
        paths = angle_paths
        if not paths:
            continue
        ring_size = len(paths[0]) + 1
        ring_mixtures = tuple(
            _ring_contextual_mixture(atom_type_mixtures[index], ring_size)
            for index in atoms3
        )
        try:
            ring_parameter, ring_contributors = _interpolate_gaff_angle(
                gaff, ring_mixtures
            )
        except (KeyError, ValueError):
            continue
        ring_theta_correction = _mixture_refit_correction(
            local_refit.get(
                f"ring{ring_size}_theta0_corrections_radian", {}
            ),
            tuple(atom_type_mixtures[index] for index in atoms3),
        )
        if (
            abs(ring_theta_correction) <= 1.0e-15
            and
            math.isclose(
                ring_parameter.force_constant_kcal_per_mol_radian2,
                parameter.force_constant_kcal_per_mol_radian2,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
            and math.isclose(
                ring_parameter.equilibrium_degrees,
                parameter.equilibrium_degrees,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
        ):
            continue
        path_weight = 1.0 / len(paths)
        for path in paths:
            angle_edges = {
                tuple(sorted((int(atoms3[0]), int(atoms3[1])))),
                tuple(sorted((int(atoms3[1]), int(atoms3[2])))),
            }
            closure_edges = {
                tuple(sorted((int(left), int(right))))
                for left, right in zip(path[:-1], path[1:], strict=True)
            }
            cycle_edges = angle_edges | closure_edges
            ring_angle_corrections.append(
                {
                    "atoms": list(atoms3),
                    "ring_size": ring_size,
                    "cycle_bonds": [
                        {
                            "atoms": list(edge),
                            "radial_factor": {
                                **_radial_factor_record(
                                    synthons, xyz, edge[0], edge[1]
                                ),
                                # Uniform C4 plateau support avoids a force cusp
                                # at the reference geometry and vanishes if any
                                # edge of the cycle opens.
                                "support_mode": "COMPACT_C4_PLATEAU",
                            },
                        }
                        for edge in sorted(cycle_edges)
                    ],
                    "base_k_hartree_per_radian2": (
                        parameter.force_constant_kcal_per_mol_radian2
                        * KCAL_MOL_TO_HARTREE
                        * local_angle_curvature_scale
                    ),
                    "base_theta0_radian": math.radians(
                        parameter.equilibrium_degrees
                    ) + theta_correction,
                    "ring_k_hartree_per_radian2": (
                        ring_parameter.force_constant_kcal_per_mol_radian2
                        * KCAL_MOL_TO_HARTREE
                        * local_angle_curvature_scale
                    ),
                    "ring_theta0_radian": (
                        math.radians(ring_parameter.equilibrium_degrees)
                        + ring_theta_correction
                    ),
                    "path_weight": path_weight,
                    "source": (
                        f"{gaff.banner}; cycle-specific donor with complete-cycle "
                        "bond-order support"
                    ),
                    "synthon_contributors": ring_contributors,
                }
            )
    # Two eta ligands joined to the same metal possess relative-pose degrees
    # of freedom that no collection of metal--donor radial terms can restrain:
    # a rigid tilt of one donor ring leaves every spoke length unchanged to
    # first order.  ORACLE supplies the multicentre interactions explicitly.
    # Compile one permutation-invariant collective pose term as the complete
    # cross product of donor--metal--donor angles.  Dividing the transferable
    # periodic-table curvature over the cross product makes the interaction
    # independent of hapticity and atom labelling.  The ordinary compact
    # radial factors on both spokes make every contribution vanish on
    # dissociation, so this is an asymptotically correct local term rather than
    # a permanent Cartesian restraint.
    haptic_by_metal: dict[int, list[Any]] = {}
    for interaction in oracle_background.haptic_interactions:
        haptic_by_metal.setdefault(int(interaction.metal_atom), []).append(interaction)
    for metal, interactions in sorted(haptic_by_metal.items()):
        for first_index, first in enumerate(interactions):
            for second in interactions[first_index + 1 :]:
                cross_pairs = tuple(
                    (int(left), int(right))
                    for left in first.donor_atoms
                    for right in second.donor_atoms
                )
                if not cross_pairs:
                    continue
                representative = _periodic_angle_record(
                    numbers,
                    synthons,
                    periodic_reference,
                    (cross_pairs[0][0], metal, cross_pairs[0][1]),
                    (
                        atom_types[cross_pairs[0][0]],
                        atom_types[metal],
                        atom_types[cross_pairs[0][1]],
                    ),
                    coordination_number=len(interactions),
                    curvature_scale=angle_curvature_scale,
                    theta0_override_radian=_cartesian_angle_radian(
                        periodic_reference,
                        cross_pairs[0][0],
                        metal,
                        cross_pairs[0][1],
                    ),
                    local_reference_source=periodic_reference_source,
                )
                collective_curvature = float(
                    representative["k_hartree_per_radian2"]
                )
                for left, right in cross_pairs:
                    record = deepcopy(representative)
                    record["atoms"] = [left, metal, right]
                    record["types"] = [
                        atom_types[left], atom_types[metal], atom_types[right]
                    ]
                    record["theta0_radian"] = _cartesian_angle_radian(
                        periodic_reference, left, metal, right
                    )
                    record["k_hartree_per_radian2"] = (
                        collective_curvature / len(cross_pairs)
                    )
                    record["radial_factors"] = [
                        _radial_factor_record(
                            synthons, periodic_reference, left, metal
                        ),
                        _radial_factor_record(
                            synthons, periodic_reference, metal, right
                        ),
                    ]
                    record["source"] = (
                        "ORACLE_HAPTIC_COLLECTIVE_POSE_FROM_"
                        + periodic_reference_source.replace(" ", "_").upper()
                    )
                    record["uncertainty_class"] = (
                        "HAPTIC_PERIODIC_TRANSFER_REQUIRES_QM_REFINEMENT"
                    )
                    record["haptic_collective_weight"] = 1.0 / len(cross_pairs)
                    angle_records.append(record)
    bridged_small_ring_network = any(
        sum(
            1
            for ring_index in ring_indices
            if len(rings.rings[ring_index].atoms) <= 4
        )
        > 1
        for ring_indices in rings.bond_to_rings.values()
    )
    for atoms4 in torsions:
        central_bond = tuple(sorted((int(atoms4[1]), int(atoms4[2]))))
        ring_indices = tuple(rings.bond_to_rings.get(central_bond, ()))
        ring_size = min(
            (len(rings.rings[index].atoms) for index in ring_indices),
            default=0,
        )
        # Several scalar dihedrals describe the same deformation in a small
        # ring.  Multiplicity division removes duplicate terminal choices,
        # but it does not remove this closed-cycle overconstraint (which is
        # strongest in fused and bridged systems).  Cap only small-ring
        # stiffness; larger rings and acyclic torsions retain the globally
        # calibrated scale.
        local_torsion_scale = torsion_global_scale
        if bridged_small_ring_network:
            local_torsion_scale = min(local_torsion_scale, 2.0)
        if ring_size and ring_size <= 4:
            local_torsion_scale = min(local_torsion_scale, 2.0)
        compiled = compile_gfnff_synthon_torsion(
            synthon_descriptors,
            atoms4,
            central_bond_order=float(synthons.bond_order(*central_bond)),
            torsion_rule=(oracle_background.torsion_rule(atoms4)
                          if torsion_construction_policy == "oracle-chemical" else None),
            construction_policy=torsion_construction_policy,
            cyclic_central_bond=(bool(ring_indices)
                                 if torsion_construction_policy == "gfnff-neutral" else False),
            reference_coordinates_angstrom=periodic_reference[
                np.asarray(atoms4, dtype=int)
            ],
            ring_size=ring_size,
        )
        if compiled is None:
            continue
        runtime_atoms = tuple(compiled["atoms"])
        central_pair_key = "-".join(
            str(value)
            for value in sorted(
                (int(numbers[atoms4[1]]), int(numbers[atoms4[2]]))
            )
        )
        torsion_types = tuple(str(atom_types[index]) for index in atoms4)
        canonical_torsion_types = min(torsion_types, tuple(reversed(torsion_types)))
        serialized_terms = []
        reference_dihedral = None
        if torsion_reference_phase_gauge or periodic_local_reference_angstrom is not None:
            from matrix_chem import Primitive, eval_primitive

            reference_dihedral = float(
                eval_primitive(
                    Primitive("dihedral", runtime_atoms), periodic_reference
                )
            )
        overridden_periods = set()
        for term in compiled["terms"]:
            periodicity = int(term["periodicity"])
            bond_order_scale = _torsion_bond_order_scale(
                torsion_bond_order_curves,
                float(compiled["central_bond_order"]),
                periodicity=periodicity,
                ring_size=ring_size,
            )
            typed_key = (
                "-".join(canonical_torsion_types)
                + f"|{periodicity}|ring{ring_size}"
            )
            typed_fourier = torsion_fourier_by_type.get(typed_key)
            if typed_fourier is None:
                amplitude = (
                    float(term["amplitude_hartree"])
                    * local_torsion_scale
                    * bond_order_scale
                    * float(
                        torsion_term_scales.get(
                            f"{central_pair_key}|{periodicity}|ring{ring_size}",
                            torsion_term_scales.get(
                                f"{central_pair_key}|{periodicity}", 1.0
                            ),
                        )
                    )
                    / torsion_central_multiplicity[central_bond]
                )
                phase = float(
                    torsion_phase_by_type.get(typed_key, term["phase_radian"])
                )
                if (reference_dihedral is not None and typed_key not in torsion_phase_by_type
                        and (ring_size or term.get("channel") == "pi"
                             or "channel" not in term)):
                    # An acyclic sigma rotor keeps the common chemical phase.
                    # Aligning every terminal path at the reference would add
                    # their barriers coherently and destroy rotor cancellation.
                    phase = periodicity * reference_dihedral - (
                        math.pi if amplitude >= 0.0 else 0.0
                    )
            else:
                # A typed Fourier value replaces the complete harmonic, not
                # each sigma/pi channel that contributes to that harmonic.
                if periodicity in overridden_periods:
                    continue
                overridden_periods.add(periodicity)
                cosine = float(typed_fourier["cosine"])
                sine = float(typed_fourier["sine"])
                amplitude = (
                    math.hypot(cosine, sine)
                    * bond_order_scale
                    / torsion_central_multiplicity[central_bond]
                )
                phase = math.atan2(sine, cosine)
            serialized_terms.append(
                {
                    **dict(term),
                    "amplitude_hartree": amplitude,
                    "phase_radian": phase,
                    "bond_order_scale": bond_order_scale,
                }
            )
        torsion_records.append(
            {
                "schema": compiled["schema"],
                "atoms": list(runtime_atoms),
                "chemical_atoms": list(atoms4),
                "construction_policy": torsion_construction_policy,
                "ring_membership_count": len(ring_indices),
                "synthon_types": list(compiled["synthon_types"]),
                "terms": serialized_terms,
                "radial_factors": [
                    _radial_factor_record(
                        synthons, periodic_reference, runtime_atoms[0], runtime_atoms[1]
                    ),
                    _radial_factor_record(
                        synthons, periodic_reference, runtime_atoms[1], runtime_atoms[2]
                    ),
                    _radial_factor_record(
                        synthons, periodic_reference, runtime_atoms[2], runtime_atoms[3]
                    ),
                ],
                "source": compiled["source"],
                "runtime_parameterization": compiled["runtime_parameterization"],
                "source_components": compiled["source_components"],
                "central_bond_order": compiled["central_bond_order"],
                "torsion_chemical_rule": compiled.get("torsion_chemical_rule", {}),
                "sigma_periodicity_source": compiled.get("sigma_periodicity_source", "GFNFF_RETAINED_CONSTRUCTION"),
                "torsion_bond_order_scale_model": "C1 smoothstep interpolation",
                "central_bond_primitive_multiplicity": int(
                    torsion_central_multiplicity[central_bond]
                ),
                "ring_size": compiled["ring_size"],
            }
        )
    if len(torsion_records) != len(torsions):
        raise ZaffSeedCoverageError(
            "automatic ZAFF-fast construction did not generate the complete primitive torsion set"
        )
    nonbonded_atoms: list[dict[str, Any]] = []
    exppe_refit = local_refit.get("exppe_global", {})
    exppe_radius_scale = float(exppe_refit.get("radius_scale", 1.0))
    exppe_epsilon_scale = float(exppe_refit.get("epsilon_scale", 1.0))
    exppe_elements = local_refit.get("exppe_elements", {})
    if not (0.75 <= exppe_radius_scale <= 1.25 and 0.10 <= exppe_epsilon_scale <= 4.0):
        raise ValueError("ZAFF0 Exp-PE refit scales are outside the certified domain")
    for index, atom_type in enumerate(atom_types):
        element_refit = exppe_elements.get(str(int(numbers[index])), {})
        element_radius_scale = float(element_refit.get("radius_scale", 1.0))
        element_epsilon_scale = float(element_refit.get("epsilon_scale", 1.0))
        if not (
            0.75 <= element_radius_scale <= 1.25
            and 0.10 <= element_epsilon_scale <= 8.0
        ):
            raise ValueError("ZAFF0 element-specific Exp-PE scales are outside the certified domain")
        coordination = float(len(graph.adjacency[index]))
        effective_radius = float(synthons.covalent_radius_eff(index))
        synthon_polarizability = float(synthons.polarizability(index))
        try:
            parameter, contributions = _interpolate_gaff_nonbonded(gaff, atom_type_mixtures[index])
        except (KeyError, ValueError):
            periodic = zaff_periodic_element_prior(numbers[index])
            parameter = (
                periodic.vdw_radius_angstrom,
                periodic.vdw_well_depth_kcal_per_mol,
            )
            contributions = [
                {
                    "type": f"Z{numbers[index]}:PERIODIC",
                    "weight": 1.0,
                    "descriptor_distance": 0.0,
                    "source": periodic.source,
                    "uncertainty_class": periodic.uncertainty_class,
                }
            ]
        nonbonded_atoms.append(
            {
                "atom": index,
                "type": atom_type,
                "rmin_half_angstrom": (
                    parameter[0] * exppe_radius_scale * element_radius_scale
                ),
                "epsilon_hartree": (
                    parameter[1]
                    * exppe_epsilon_scale
                    * element_epsilon_scale
                    * KCAL_MOL_TO_HARTREE
                ),
                "atomic_charge": float(charges[index]),
                "polarizability_bohr3": (synthon_polarizability * ANGSTROM3_TO_BOHR3),
                "oracle_synthon_descriptors": {
                    "continuous_coordination": coordination,
                    "effective_covalent_radius_angstrom": effective_radius,
                    "environmental_polarizability_angstrom3": synthon_polarizability,
                    "direct_charm_ring_coordinates": atom_ring_coordinates[index],
                },
                "synthon_contributors": contributions,
                "parameter_source": (
                    "GAFF2_SYNTHON_INTERPOLATION"
                    if atom_type_mixtures[index]
                    else "ZAFF_COMPLETE_PERIODIC_TABLE_PRIOR"
                ),
            }
        )
    charge_response = {
        **_compile_reference_charge_response(xyz, nonbonded_atoms),
        # ZAFF0 carries transferable Gaussian charges.  Geometry exploration
        # uses those fixed charges by default; variational QEq/SQE remains an
        # explicit higher-cost option and must not create a polarization
        # catastrophe before its short-range response has been parametrized.
        "default_model": "frozen_gaussian",
    }
    hydrogen_bonds = _compile_zaff0_hydrogen_bonds(
        numbers,
        xyz,
        bonds,
        synthons,
        local_refit.get("hbond_residual", {}),
    )
    # Retain the declared, unfitted zero couplings expected by the common
    # geminal-refinement workflow. Their energy and derivatives are zero.
    geminal_zero_terms = [
        {
            "center_atom_zero_based": center,
            "hydrogens_zero_based": list(pair),
            "force_constant_hartree_per_bohr2": 0.0,
            "status": "UNFITTED_ZERO",
        }
        for center, number in enumerate(numbers) if number != 1
        for pair in combinations(
            sorted(
                right if left == center else left
                for left, right in bonds
                if center in (left, right)
                and numbers[right if left == center else left] == 1
            ), 2,
        )
    ]
    model = {
        "schema": ZAFF_SEED_MODEL_SCHEMA,
        "geminal_xh_couplings": geminal_zero_terms,
        "functional_profile": "ZAFF_FAST",
        "domains": ["complete_periodic_table_Z1_Z118"],
        "parameterization_regime": "LOCAL_DONOR_THEN_COMPLETE_PERIODIC_TABLE_PRIOR",
        "zoom_contract": {
            "universal": "PERIODIC_ATOMIC_PRIORS_PLUS_ORACLE_CONTINUOUS_PERCEPTION",
            "class_specific": ("DONOR_LIBRARY_PARAMETERS_INTERPOLATED_BY_ORACLE_SYNTHONS"),
            "molecule_specific": (
                "QM_REFINEMENT_WITH_EXPLICIT_COUPLINGS_AND_PIC_SONIC_CHARM_COORDINATE_CHARTS"
            ),
            "realized_level": "LOCAL_WHEN_AVAILABLE_OTHERWISE_PERIODIC_Z1_Z118",
        },
        "parameter_inference_contract": {
            "available_routes": [
                "PHYSICS_BASED_HEURISTICS",
                "QM_FITTING",
            ],
            "realized_route": "PHYSICS_BASED_HEURISTICS_AND_DONOR_INTERPOLATION",
            "invariants": [
                "CONTINUOUS_ENERGY_AND_REQUIRED_DERIVATIVES",
                "PHYSICALLY_CORRECT_ASYMPTOTIC_LIMITS",
                "PROVENANCE_AND_UNCERTAINTY_RECORDED",
            ],
        },
        "architecture_contract": {
            "energy_partition": (
                "TOPOLOGY_INDEPENDENT_COLLECTIVE_FIELD_PLUS_"
                "LOCAL_SYMMETRY_AWARE_COVALENT_CORRECTIONS"
            ),
            "collective_pair_policy": (
                "ALL_PAIRS_WITH_LOCAL_TERMS_REFIT_TO_1_2_1_3_ELECTROSTATICS"
                if local_electrostatics_policy == "REFIT_LOCAL_TERMS"
                else "GAUSSIAN_ELECTROSTATICS_EXCLUDES_FIXED_1_2_1_3_PAIRS"
            ),
            "local_terms": ("STRETCH_BEND_TORSION_AND_SELECTED_COUPLINGS_WITH_PHYSICAL_LIMITS"),
            "selection_metric": {
                "form": "CONSTRAINED_PARETO_VECTOR_NOT_ARBITRARY_SCALAR_SUM",
                "accuracy": "CARTESIAN_HESSIAN_AND_MODE_SUBSPACE_ERROR",
                "locality": "LOCAL_COORDINATE_AND_COUPLING_SUPPORT",
                "sparsity": "ACTIVE_PARAMETER_AND_COUPLING_COUNT",
                "symmetry": "LOCAL_SONIC_COMPRESSION_AT_EQUAL_CARTESIAN_ERROR",
            },
            "special_coordinates": {
                "rings": "SMITH_CHARM_IMPLEMENTED",
                "generic": "SERIALIZABLE_SPECIAL_BASIS_IMPLEMENTED",
                "transition_metals": (
                    "SMITH_INTERACTION_CENTER_AND_NO_CEILING_LOCAL_SALC_IMPLEMENTED"
                ),
            },
            "large_system": {
                "short_range": "PAIR_LIST",
                "long_range_electrostatics": "LAPLACE_FMM",
                "dense_hessian": "REFERENCE_VALIDATION_ONLY",
            },
        },
        "atoms": list(symbols),
        "atom_types": list(atom_types),
        "synthon_type_keys": list(synthon_type_keys),
        "synthon_descriptors": [
            {
                "atomic_number": int(item.atomic_number),
                "values": [float(value) for value in item.values],
            }
            for item in synthon_descriptors
        ],
        "atom_type_mixtures": [list(items) for items in atom_type_mixtures],
        "topology_bonds": [list(pair) for pair in bonds],
        "bonds": bond_records,
        "angles": angle_records,
        "out_of_planes": out_of_plane_records,
        "ring_angle_corrections": ring_angle_corrections,
        "torsions": torsion_records,
        "torsion_construction_policy": torsion_construction_policy,
        "periodic_angle_prior": periodic_angle_prior,
        "ring_coordinates": ring_coordinate_records,
        "nonbonded_atoms": nonbonded_atoms,
        "hydrogen_bonds": hydrogen_bonds,
        "charge_response": charge_response,
        "fast_exploration": {
            "schema": "matrix.zaff.fast_rigid_torsional.v1",
            "zoom_level": ZAFF_FAST_RIGID_TORSIONAL_ZOOM,
            "purpose": "INITIAL_CONFORMER_AND_INTERMOLECULAR_EXPLORATION",
            "rigid_constraints": [
                "INTRAMOLECULAR_BOND_LENGTHS",
                "INTRAMOLECULAR_VALENCE_ANGLES",
                "INTERMOLECULAR_FRAGMENT_INTERNAL_GEOMETRIES",
            ],
            "active_terms": [
                "INTRAMOLECULAR_FOUR_SYNTHON_TORSIONAL_FOURIER",
                "ALL_PAIR_EXPPE",
                "ALL_PAIR_GAUSSIAN_ELECTROSTATICS",
            ],
            "omitted_terms": [
                "STRETCH",
                "BEND",
                "POLARIZATION",
                "GENERAL_COORDINATE_TRANSFORMATIONS",
            ],
            "coordinate_runtime": ("DIRECT_CARTESIAN_DIHEDRAL_AND_SE3_POSE_NO_PIC_SONIC_B_MATRIX"),
            "derivative_contract": "ANALYTIC_E_G_HVP",
            "parallel_contract": ("CANDIDATE_BATCH_PARALLEL_PLUS_PAIR_LIST_AND_FMM_BACKENDS"),
        },
        "nonbonded": {
            "vdw_model": "GAFF_WHEN_AVAILABLE_OTHERWISE_PERIODIC_UFF_TO_ZAFF_EXPPE",
            "mixing_rule": "LORENTZ_BERTHELOT_RMIN_HALF_SUM_EPSILON_GEOMETRIC",
            "collective_pair_policy": (
                "ALL_PAIRS_NO_TOPOLOGY_CLASSES"
                if local_electrostatics_policy == "REFIT_LOCAL_TERMS"
                else "FIXED_COVALENT_GRAPH_1_2_1_3_ELECTROSTATIC_EXCLUSIONS"
            ),
            "local_electrostatics_policy": local_electrostatics_policy,
            "parameter_transfer": (
                "ORACLE_SYNTHON_INTERPOLATION_IN_CNA_PI_CHARGE_WITH_RADIUS_"
                "POLARIZABILITY_AND_DIRECT_CHARM_RING_STATE"
            ),
            "short_range_overlap_switch": (
                "CONTINUOUS_RATIONAL_DISTANCE_SWITCH_NO_1_2_1_3_1_4_CLASSES"
            ),
            "short_range_cutoff_angstrom": 12.0,
            "neighbor_list_minimum_atoms": 64,
            "fmm_minimum_atoms": 256,
            "fmm_precision": 1.0e-10,
            "excluded_terms": ["D4_DISPERSION", "THREE_BODY_REPULSION"],
            "polarization": {
                "status": "ACTIVE_LOCAL_SPLIT_CHARGE_QEQ_SQE",
                "schema": "matrix.zaff.split_charge_response.v1",
                "reference_charges": realized_charge_source,
                "site_policy": (
                    "ATOMIC_DEFAULT_WITH_AFFINE_LONE_PAIR_AND_OTHER_VIRTUAL_SITES_SUPPORTED"
                ),
                "charge_conservation": "EXACT_INCIDENCE_MATRIX_COLUMN_SUM_ZERO",
                "damping": "SMOOTH_DISTANCE_SWITCHED_LOCAL_CHARGE_FLOW",
                "solver": (
                    "VARIATIONAL_IMPLICIT_LOCAL_PAIR_SITE_SCHUR_WITH_"
                    "COMPACT_SUPPORT"
                ),
                "united_atom_option": "OPTIONAL_METHYL_CH3_ZOOM_LEVEL",
                "large_system_status": ("LINEAR_MEMORY_PAIR_CHUNKS_PLUS_FMM_GAUSSIAN_OPERATOR"),
                "forbidden_implicit_fallback": "EEQ",
                "induced_dipole_role": "COMPARISON_ONLY_NOT_COMBINED_BY_DEFAULT",
            },
        },
        "charge_model": (
            "CM5"
            if cm5_mayer_level
            else (
                realized_charge_source
                if external_population_level
                else "ORACLE_CERTIFIED_ELECTRONEGATIVITY_WITH_ZERO_UNCOVERED_ATOMS"
            )
        ),
        "charge_source": realized_charge_source,
        "bond_order_source": realized_bond_order_source,
        "electronic_observable_level": (
            "QM_CM5_MAYER"
            if cm5_mayer_level
            else (
                "EXPLICIT_PAIRED"
                if external_population_level
                else "ORACLE_ELECTRONEGATIVITY_PAULING"
            )
        ),
        "electronic_observables": {
            "pairing_contract": "COMPLETE_CM5_MAYER_OR_COMPLETE_ORACLE_FALLBACK",
            "mixing_forbidden": True,
            "charge_provenance": charge_provenance.to_record(),
            "bond_order_provenance": bond_order_provenance.to_record(),
            "charges": [float(value) for value in charges],
            "bond_orders": [
                {
                    "atoms": [left, right],
                    "value": float(synthons.bond_order(left, right)),
                }
                for left, right in bonds
            ],
        },
        "fragment_provenance": [dict(item) for item in fragment_provenance],
        "parameter_provenance": {
            "gaff_banner": gaff.banner,
            "gaff_path": gaff.source_path,
            "gaff_sha256": gaff.source_sha256,
            "gaff_origin": gaff.source_origin,
            "gaff_license": gaff.source_license,
            "stretch_source": "MM3 Morse synthon interpolation",
            "torsion_source": "GFN-FF-analogous synthon torsion rules in ZAFF functional form",
            "zaff_fast_automatic_inputs": ["INTRINSIC_CM5_DEPURATED_AT_USE", "MAYER", "SYNTHONS"],
            "coverage_gap_policy": (
                "RULE_BASED_EXTRAPOLATION_GFNFF_ANALOGUE_ZAFF_FORMS_CM5_MAYER_SYNTHONS"
            ),
            "periodic_local_reference": {
                "source": periodic_reference_source,
                "externally_prepared": periodic_local_reference_angstrom is not None,
                "use": "ZAFF_FORM_REFERENCE_LENGTHS_AND_ANGLES_FOR_UNCOVERED_LOCAL_CLASSES",
            },
            "zaff1_hessian_residual": (
                "H_QM_MINUS_ZAFF_FAST_NONBONDED_ELECTROSTATIC_AND_OTHER_FIXED_TERMS"
            ),
            "atom_type_contract": (
                "CONTINUOUS_ORACLE_SYNTHON_MEMBERSHIP; DOMINANT_GAFF_LABEL_IS_DIAGNOSTIC_ONLY"
            ),
            "missing_heteronuclear_alpha_rule": (
                "DIRECT_AB_THEN_GEOMETRIC_MEAN_OF_INTERPOLATED_AA_AND_BB"
            ),
            "oracle_background": oracle_background.provenance(),
            "oracle_electrostatic_coverage": {
                "policy": (
                    "EXPLICIT_CM5_ALL_ATOMS"
                    if cm5_charges is not None
                    else "ORACLE_CERTIFIED_LOCAL_LIBRARY_ELSE_ZERO"
                ),
                "zero_charge_atoms": list(zero_charge_atoms),
                "declared_total_charge": int(charge),
                "realized_total_charge": float(np.sum(charges)),
                "local_pair_treatment": local_electrostatics_policy,
            },
        },
    }
    if periodic_local_reference_angstrom is not None:
        model, stationarity = _refit_periodic_reference_stationarity(
            model,
            periodic_reference,
            source=periodic_reference_source,
        )
        model["parameter_provenance"]["periodic_local_reference"][
            "stationarity_compensation"
        ] = stationarity
    return model


def _refit_periodic_reference_stationarity(
    model: Mapping[str, Any],
    reference_coordinates_angstrom: np.ndarray,
    *,
    source: str,
    target_gradient_hartree_per_bohr: np.ndarray | None = None,
    gradient_projector: np.ndarray | None = None,
    fit_target: str | None = None,
    group_by_chemical_class: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compensate the local bare centers against the complete ZAFF0 field.

    A periodic-table provider supplies a *total-field* reference geometry.
    Its bond lengths and angles therefore cannot simply be copied into the
    individual covalent terms: all-pair Gaussian electrostatics, Exp-PE, and
    torsions generally exert nonzero forces there.  ORACLE groups equivalent
    local terms; this construction-time solve shifts only their bare centers
    until the complete field is stationary.  No 1-2/1-3 exclusions are made.
    """

    from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime

    candidate = deepcopy(dict(model))
    reference = np.asarray(reference_coordinates_angstrom, dtype=float)
    target = (np.zeros(reference.size) if target_gradient_hartree_per_bohr is None
              else np.asarray(target_gradient_hartree_per_bohr, dtype=float).reshape(-1))
    projector = (None if gradient_projector is None
                 else np.asarray(gradient_projector, dtype=float))
    if target.shape != (reference.size,) or not np.all(np.isfinite(target)):
        raise ValueError('reference gradient must contain one finite value per Cartesian component')
    if projector is not None and (
            projector.shape != (reference.size, reference.size)
            or not np.all(np.isfinite(projector))
            or not np.allclose(projector, projector.T, atol=1.e-10)
            or not np.allclose(projector@projector, projector, atol=1.e-10)):
        raise ValueError('gradient projector must be finite, symmetric and idempotent')
    atom_types = tuple(map(str, candidate["atom_types"]))

    groups: list[tuple[str, tuple[int, ...], float, float]] = []
    bond_groups: dict[tuple[Any, ...], list[int]] = {}
    for index, record in enumerate(candidate.get("bonds", ())):
        left, right = map(int, record["atoms"])
        signature = (
            str(record.get("functional_form", "")),
            tuple(sorted((atom_types[left], atom_types[right]))),
            str(record.get("uncertainty_class", "")),
            str(record.get("source", "")),
        )
        if not group_by_chemical_class:
            signature += (index,)
        bond_groups.setdefault(signature, []).append(index)
    for indices in bond_groups.values():
        # The reference distance belongs to the fit target, not to the local
        # chemical class.  Including its last digits in the key split
        # symmetry-equivalent coordinates and allowed a stationarity solve to
        # overfit numerical asymmetry.  A local center is only a compensating
        # bare parameter, but moving it by more than 0.08 A would no longer be
        # a transferable refit of the provider field.
        groups.append(("bond", tuple(indices), 0.02, 0.08))

    angle_groups: dict[tuple[Any, ...], list[int]] = {}
    for index, record in enumerate(candidate.get("angles", ())):
        # A collective haptic pose is centered exactly at the ORACLE provider
        # geometry and has zero first derivative there.  It supplies missing
        # transverse curvature; using it to compensate unrelated all-pair
        # forces would shift the pose itself and can turn that curvature
        # negative.
        if str(record.get("source", "")).startswith(
            "ORACLE_HAPTIC_COLLECTIVE_POSE_FROM_"
        ):
            continue
        left, center, right = map(int, record["atoms"])
        signature = (
            atom_types[center],
            tuple(sorted((atom_types[left], atom_types[right]))),
            bool(record.get("linear", False)),
            str(record.get("uncertainty_class", "")),
            str(record.get("source", "")),
        )
        if not group_by_chemical_class:
            signature += (index,)
        angle_groups.setdefault(signature, []).append(index)
    for indices in angle_groups.values():
        # As for bonds, equivalence is chemical and cannot depend on the last
        # digits of one Cartesian realization.  Fifteen degrees is a generous
        # upper bound for compensating all-pair nonlocal forces while retaining
        # the local angular class supplied by ORACLE.
        groups.append(("angle", tuple(indices), math.radians(2.0), math.radians(15.0)))

    def apply_shift(payload: dict[str, Any], group, shift: float) -> None:
        family, indices, _scale, _limit = group
        records = payload["bonds" if family == "bond" else "angles"]
        for index in indices:
            record = records[index]
            if family == "bond":
                record["r0_angstrom"] = float(record["r0_angstrom"]) + shift
                if record.get("functional_form") == "INVERSE_POWER_STRETCH":
                    record["exponent"] = float(record["alpha_per_angstrom"]) * float(
                        record["r0_angstrom"]
                    )
            else:
                record["theta0_radian"] = float(record["theta0_radian"]) + shift

    def gradient(payload: Mapping[str, Any]) -> np.ndarray:
        residual = np.asarray(
            ZaffSeedDynamicsRuntime(payload)
            .evaluate(reference)
            .gradient_hartree_per_bohr,
            dtype=float,
        ).reshape(-1)-target
        return residual if projector is None else projector@residual

    initial_gradient = gradient(candidate)
    current_gradient = initial_gradient
    cumulative = np.zeros(len(groups), dtype=float)
    accepted_iterations = 0
    for _iteration in range(24):
        if float(np.max(np.abs(current_gradient))) <= 1.0e-7 or not groups:
            break
        jacobian = np.empty((current_gradient.size, len(groups)), dtype=float)
        for column, group in enumerate(groups):
            step = 2.0e-4 if group[0] == "bond" else 2.0e-5
            displaced = deepcopy(candidate)
            apply_shift(displaced, group, step)
            jacobian[:, column] = (gradient(displaced) - current_gradient) / step
        scales = np.asarray([group[2] for group in groups], dtype=float)
        scaled_jacobian = jacobian * scales[None, :]
        # The small Tikhonov row selects the minimum chemically scaled update
        # if ORACLE's local classes contain a redundant direction.
        ridge = 1.0e-8 * max(float(np.linalg.norm(scaled_jacobian)), 1.0)
        lhs = np.vstack((scaled_jacobian, ridge * np.eye(len(groups))))
        rhs = np.concatenate((-current_gradient, np.zeros(len(groups))))
        scaled_step = np.linalg.lstsq(lhs, rhs, rcond=1.0e-11)[0]
        proposed = scaled_step * scales
        for index, group in enumerate(groups):
            remaining = group[3] - abs(cumulative[index])
            proposed[index] = float(np.clip(proposed[index], -remaining, remaining))
        baseline = float(np.linalg.norm(current_gradient))
        accepted = False
        for damping in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial = deepcopy(candidate)
            for group, value in zip(groups, proposed, strict=True):
                apply_shift(trial, group, damping * float(value))
            trial_gradient = gradient(trial)
            if float(np.linalg.norm(trial_gradient)) < baseline:
                candidate = trial
                current_gradient = trial_gradient
                cumulative += damping * proposed
                accepted_iterations += 1
                accepted = True
                break
        if not accepted:
            break

    report = {
        "schema": "matrix.architect.zaff0-total-field-stationarity.v1",
        "owner": "ORACLE",
        "reference_source": source,
        "fit_target": fit_target or (
            "GFNFF_MINUS_CM5_1_2_1_3_ELECTROSTATICS"
            if candidate["nonbonded"]["local_electrostatics_policy"]
            == "REFIT_LOCAL_TERMS"
            else "DIRECT_GFNFF_WITH_1_2_1_3_ELECTROSTATICS_ABSENT"
        ),
        "all_pair_gaussian_electrostatics_retained": (
            candidate["nonbonded"]["local_electrostatics_policy"]
            == "REFIT_LOCAL_TERMS"
        ),
        "all_pair_exp_pe_retained": True,
        "hard_topological_exclusions": (
            candidate["nonbonded"]["local_electrostatics_policy"]
            == "EXCLUDE_1_2_1_3"
        ),
        "bond_parameter_groups": len(bond_groups),
        "angle_parameter_groups": len(angle_groups),
        "accepted_iterations": accepted_iterations,
        "gradient_condition": "TOTAL_CARTESIAN" if projector is None else "SUPPLIED_PROJECTED_SUBSPACE",
        "parameter_grouping": "CHEMICAL_CLASS" if group_by_chemical_class else "DECLARED_LOCAL_PRIMITIVES",
        "target_gradient_hartree_per_bohr": target.tolist(),
        "initial_max_gradient_hartree_per_bohr": float(
            np.max(np.abs(initial_gradient))
        ),
        "final_max_gradient_hartree_per_bohr": float(
            np.max(np.abs(current_gradient))
        ),
        "parameter_shifts": [
            {
                "family": group[0],
                "term_indices": list(group[1]),
                "shift": float(value),
                "unit": "angstrom" if group[0] == "bond" else "radian",
            }
            for group, value in zip(groups, cumulative, strict=True)
            if abs(float(value)) > 1.0e-14
        ],
    }
    return candidate, report


def build_zaff_seed_force_field(
    atoms: Sequence[str],
    coordinates_angstrom: np.ndarray,
    cm5_charges: Sequence[float] | None = None,
    *,
    mayer_bond_orders: Mapping[tuple[int, int], float] | None = None,
    gaff_path: Path | str | None = None,
    charge: int = 0,
    multiplicity: int = 1,
    charge_source: str = "APOC CM5 full molecule",
    bond_order_source: str = "APOC Mayer full molecule",
    charge_owner: ElectronicObservableOwner | str = ElectronicObservableOwner.APOC,
    bond_order_owner: ElectronicObservableOwner | str = ElectronicObservableOwner.APOC,
    fragment_provenance: Sequence[Mapping[str, Any]] = (),
    local_electrostatics_policy: str = "REFIT_LOCAL_TERMS",
    periodic_local_reference_angstrom: np.ndarray | None = None,
    periodic_local_reference_source: str = "ORACLE periodic local prior",
    periodic_bond_prior: str = "canonical",
    periodic_angle_prior: str = "canonical",
    torsion_construction_policy: str = "oracle-chemical",
):
    """Build a serializable ZAFF field backed by the diagonal physical runtime."""

    from .model import ZaffForceField

    model = compile_zaff_seed_model(
        atoms,
        coordinates_angstrom,
        cm5_charges,
        mayer_bond_orders=mayer_bond_orders,
        gaff_path=gaff_path,
        charge_source=charge_source,
        bond_order_source=bond_order_source,
        charge_owner=charge_owner,
        bond_order_owner=bond_order_owner,
        fragment_provenance=fragment_provenance,
        charge=charge,
        local_electrostatics_policy=local_electrostatics_policy,
        periodic_local_reference_angstrom=periodic_local_reference_angstrom,
        periodic_local_reference_source=periodic_local_reference_source,
        periodic_bond_prior=periodic_bond_prior,
        periodic_angle_prior=periodic_angle_prior,
        torsion_construction_policy=torsion_construction_policy,
    )
    from matrix_zaff.seed_runtime import evaluate_zaff_seed_model as evaluate_runtime

    reference = evaluate_runtime(model, coordinates_angstrom, hessian=True)
    return ZaffForceField(
        atoms=tuple(str(value) for value in atoms),
        reference_coordinates_angstrom=np.asarray(coordinates_angstrom, dtype=float),
        energy_reference_hartree=reference.energy_hartree,
        gradient_reference_hartree_per_bohr=reference.gradient_hartree_per_bohr,
        hessian_hartree_per_bohr2=np.asarray(reference.hessian_hartree_per_bohr2),
        coordinate_contract={
            "owner": "ORACLE",
            "model": "TRANSFERABLE_DIAGONAL_VALENCE_PLUS_NONBONDED",
            "topology_bonds": list(model["topology_bonds"]),
        },
        metadata={
            "identifier": "ZAFF_TRANSFERABLE_SEED",
            "charge": int(charge),
            "multiplicity": int(multiplicity),
            "diagonal_seed_model": model,
            "full_fit_priors": zaff_seed_full_fit_priors(model),
            "nonbonded_parameters": {
                "regional_neighbor_cutoff_angstrom": 12.0,
                "neighbor_list_minimum_atoms": 64,
                "fmm_minimum_atoms": 256,
                "fmm_precision": 1.0e-10,
            },
        },
    )


def zaff_seed_full_fit_priors(
    model: Mapping[str, Any],
    *,
    stretch_weight: float = 1.0,
    bend_weight: float = 0.5,
    torsion_weight: float = 0.25,
    nonbonded_weight: float = 0.5,
) -> dict[str, Any]:
    """Expose a seed model as auditable regularized priors for a full QM fit."""

    if model.get("schema") != ZAFF_SEED_MODEL_SCHEMA:
        raise ValueError("full-fit priors require a ZAFF diagonal seed model")
    weights = {
        "stretch": _positive_weight(stretch_weight, "stretch"),
        "bend": _positive_weight(bend_weight, "bend"),
        "torsion": _positive_weight(torsion_weight, "torsion"),
        "nonbonded": _positive_weight(nonbonded_weight, "nonbonded"),
    }
    return {
        "schema": ZAFF_SEED_PRIOR_SCHEMA,
        "role": "INITIAL_VALUES_AND_REGULARIZED_PRIORS_NOT_HARD_CONSTRAINTS",
        "weights": weights,
        "initial_parameters": {
            "bonds": list(model["bonds"]),
            "angles": list(model["angles"]),
            "torsions": list(model["torsions"]),
            "nonbonded_atoms": list(model["nonbonded_atoms"]),
        },
        "fit_audit_contract": {
            "per_parameter": [
                "initial_value",
                "fitted_value",
                "signed_displacement",
                "prior_weight",
                "normalized_displacement",
            ],
            "aggregate": ["prior_penalty", "qm_residual", "effective_prior_rank"],
        },
    }


def assemble_fragment_cm5_charges(
    natoms: int,
    fragments: Sequence[Mapping[str, Any]],
    *,
    molecular_charge: int,
    tolerance: float = 5.0e-4,
) -> tuple[np.ndarray, tuple[dict[str, Any], ...]]:
    """Assemble nonoverlapping fragment CM5 vectors in full atom order."""

    charges = np.full(int(natoms), np.nan, dtype=float)
    provenance: list[dict[str, Any]] = []
    for raw in fragments:
        identifier = str(raw.get("id", "")).strip()
        atoms = tuple(int(value) for value in raw.get("atoms", ()))
        values = np.asarray(raw.get("cm5_charges", ()), dtype=float).reshape(-1)
        if not identifier or not atoms or len(set(atoms)) != len(atoms):
            raise ValueError("each CM5 fragment needs an id and unique zero-based atoms")
        if len(values) != len(atoms) or np.any(~np.isfinite(values)):
            raise ValueError(f"CM5 fragment {identifier} has an incomplete charge vector")
        if min(atoms) < 0 or max(atoms) >= int(natoms):
            raise ValueError(f"CM5 fragment {identifier} contains an out-of-range atom")
        if np.any(np.isfinite(charges[list(atoms)])):
            raise ValueError("CM5 fragments must not overlap")
        charges[list(atoms)] = values
        provenance.append(
            {
                "id": identifier,
                "atoms": list(atoms),
                "charge_sum": float(np.sum(values)),
                "source": str(raw.get("source", "APOC CM5 fragment")),
            }
        )
    if np.any(~np.isfinite(charges)):
        missing = np.flatnonzero(~np.isfinite(charges)).tolist()
        raise ValueError(f"CM5 fragments do not cover full molecule atoms: {missing}")
    residual = float(molecular_charge) - float(np.sum(charges))
    if abs(residual) > float(tolerance):
        raise ValueError(f"fragment CM5 sum differs from molecular charge by {residual:+.6f} e")
    # Only numerical quadrature drift is distributed; chemically meaningful
    # fragment charge differences are never silently renormalized.
    charges += residual / int(natoms)
    return charges, tuple(provenance)


def _compile_reference_charge_response(
    coordinates_angstrom: np.ndarray,
    nonbonded_atoms: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compile the reference local split-charge response without graph classes."""

    sites = tuple(
        ChargeResponseSite(
            reference_charge=float(item["atomic_charge"]),
            gaussian_width_bohr=max(
                0.30,
                float(item["oracle_synthon_descriptors"]["effective_covalent_radius_angstrom"])
                / BOHR_TO_ANGSTROM,
            ),
            atom_weights=((int(item["atom"]), 1.0),),
            label=f"ATOM_{int(item['atom']) + 1}",
        )
        for item in nonbonded_atoms
    )
    return {
        "schema": "matrix.zaff.split_charge_response.v1",
        "role": "PRIMARY_ZAFF_POLARIZABLE_RESPONSE",
        "reference_geometry_angstrom": np.asarray(coordinates_angstrom, dtype=float).tolist(),
        "sites": [
            {
                "reference_charge": site.reference_charge,
                "gaussian_width_bohr": site.gaussian_width_bohr,
                "atom_weights": [list(item) for item in site.atom_weights],
                "label": site.label,
            }
            for site in sites
        ],
        "channel_generator": {
            "representation": "IMPLICIT_LOCAL_PAIR_SITE_SCHUR",
            "response_lengths": [
                max(float(item["polarizability_bohr3"]), 1.0e-8) ** (-1.0 / 3.0)
                for item in nonbonded_atoms
            ],
            "rmin_half_angstrom": [float(item["rmin_half_angstrom"]) for item in nonbonded_atoms],
            "hardness_rule": "HALF_SUM_OF_SITE_RESPONSE_LENGTHS",
            "switch_minimum_angstrom": 4.0,
            "switch_scale": 1.25,
            "switch_exponent": 6,
            "channel_cutoff_angstrom": 12.0,
            "taper_start_fraction": 0.75,
            "cutoff_form": "RATIONAL_TIMES_C2_QUINTIC_COMPACT_SUPPORT",
            "pair_chunk_size": 65536,
            "reference_bias_rule": ("REFERENCE_SWITCH_TIMES_REFERENCE_POTENTIAL_DIFFERENCE"),
            "flows": "ELIMINATED_VARIATIONALLY_NOT_MATERIALIZED",
        },
        "site_extension_contract": (
            "AFFINE_LONE_PAIR_RING_INTERACTION_AND_UNITED_ATOM_SITES_SUPPORTED"
        ),
        "channel_policy": "LOCAL_VERLET_PAIRS_WITH_C2_COMPACT_SUPPORT",
        "hardness_prior": "ORACLE_POLARIZABILITY_INVERSE_RESPONSE_LENGTH",
        "decision_record": ("docs/architecture/ADR-0021-ZAFF-CONSTRAINED-CHARGE-RESPONSE.md"),
    }


def _valence_angles(graph) -> tuple[tuple[int, int, int], ...]:
    result = []
    for center in range(graph.natoms):
        neighbors = sorted(int(value) for value in graph.adjacency[center])
        for position, left in enumerate(neighbors):
            for right in neighbors[position + 1 :]:
                result.append((left, center, right))
    return tuple(result)


def _valence_torsions(
    graph, coordinates_angstrom: np.ndarray
) -> tuple[tuple[int, int, int, int], ...]:
    result: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for middle_left, middle_right in sorted(tuple(sorted(pair)) for pair in graph.bonds):
        for left in sorted(set(graph.adjacency[middle_left]) - {middle_right}):
            for right in sorted(set(graph.adjacency[middle_right]) - {middle_left}):
                raw = (int(left), int(middle_left), int(middle_right), int(right))
                if len(set(raw)) != 4:
                    # A three-membered ring or a fused closure can expose the
                    # same atom at both ends of a nominal torsion.  It is not a
                    # valid four-atom ZAFF torsion and must not reach the
                    # synthon compiler.
                    continue
                xyz = np.asarray(coordinates_angstrom, dtype=float)
                first_axis = xyz[middle_right] - xyz[middle_left]
                left_axis = xyz[left] - xyz[middle_left]
                right_axis = xyz[right] - xyz[middle_right]
                first_norm = np.linalg.norm(first_axis)
                left_norm = np.linalg.norm(left_axis)
                right_norm = np.linalg.norm(right_axis)
                if min(first_norm, left_norm, right_norm) <= 1.0e-12:
                    continue
                left_sine = np.linalg.norm(np.cross(left_axis, first_axis)) / (
                    left_norm * first_norm
                )
                right_sine = np.linalg.norm(np.cross(right_axis, first_axis)) / (
                    right_norm * first_norm
                )
                # A torsion is undefined when either terminal bond lies on
                # the central axis.  GFN-FF applies the same geometric skip
                # (including all sp/triple-bond cases).
                if min(left_sine, right_sine) <= 1.0e-5:
                    continue
                key = min(raw, tuple(reversed(raw)))
                if key not in seen:
                    seen.add(key)
                    result.append(key)
    return tuple(result)


def _compile_zaff0_out_of_plane_terms(
    gaff: GaffParameterSet,
    numbers,
    atom_types,
    graph,
    synthons,
    coordinates_angstrom: np.ndarray,
    *,
    global_scale: float,
) -> list[dict[str, Any]]:
    """Compile transferable planar-center terms with three-bond support."""

    scale = float(global_scale)
    if not math.isfinite(scale) or not 0.10 <= scale <= 10.0:
        raise ValueError("ZAFF0 out-of-plane curvature scale is outside the certified domain")
    xyz = np.asarray(coordinates_angstrom, dtype=float)
    records: list[dict[str, Any]] = []
    for center, adjacent in enumerate(graph.adjacency):
        neighbors = tuple(sorted(int(value) for value in adjacent))
        if len(neighbors) != 3:
            continue
        left = xyz[neighbors[0]] - xyz[center]
        right = xyz[neighbors[1]] - xyz[center]
        vector = xyz[neighbors[2]] - xyz[center]
        denominator = np.linalg.norm(vector) * np.linalg.norm(np.cross(left, right))
        if denominator <= 1.0e-12:
            continue
        sine = float(np.clip(np.dot(vector, np.cross(left, right)) / denominator, -1.0, 1.0))
        chi = -math.asin(sine)
        if abs(chi) > math.radians(12.0):
            continue
        center_type = str(atom_types[center])
        neighbor_types = tuple(str(atom_types[index]) for index in neighbors)
        matches = []
        for order, parameter in enumerate(gaff.impropers):
            pattern = tuple(str(value) for value in parameter.types)
            if pattern[2] not in {"X", center_type}:
                continue
            for candidate in permutations(neighbor_types):
                expected = (pattern[0], pattern[1], pattern[3])
                if all(item == "X" or item == value for item, value in zip(expected, candidate, strict=True)):
                    score = 4 * int(pattern[2] != "X") + sum(
                        int(item != "X") for item in expected
                    )
                    matches.append((score, -order, parameter))
                    break
        if matches:
            _score, _order, parameter = max(matches, key=lambda item: (item[0], item[1]))
            barrier = float(parameter.barrier_kcal_per_mol) * KCAL_MOL_TO_HARTREE
            periodicity = int(parameter.periodicity)
            source = f"{gaff.banner}; most-specific improper donor"
        else:
            barrier = 1.1 * KCAL_MOL_TO_HARTREE
            periodicity = 2
            source = "ZAFF periodic planar-center fallback"
        curvature = scale * barrier * periodicity**2
        records.append(
            {
                "atoms": [center, *neighbors],
                "curvature_hartree_per_radian2": curvature,
                "c0_hartree": 0.0,
                "c2_hartree": 0.5 * curvature,
                "c4_hartree": curvature / 6.0,
                "c6_hartree": 0.0,
                "reference_chi_radian": chi,
                "center_element": int(numbers[center]),
                "center_bond_order_sum": float(
                    sum(max(float(synthons.bond_order(center, item)), 0.20) for item in neighbors)
                ),
                "radial_factors": [
                    _radial_factor_record(synthons, xyz, center, item) for item in neighbors
                ],
                "source": source,
            }
        )
    return records


def _validated_atomic_charges(values: Sequence[float], natoms: int) -> np.ndarray:
    charges = np.asarray(values, dtype=float).reshape(-1)
    if len(charges) != int(natoms) or np.any(~np.isfinite(charges)):
        raise ValueError("ZAFF seed compilation requires one finite charge per atom")
    return charges


def _periodic_morse_bond_record(numbers, synthons, left, right, distance):
    """Build the explicit low-confidence ZAFF Morse prior for any element pair."""

    first = zaff_periodic_element_prior(int(numbers[left]))
    second = zaff_periodic_element_prior(int(numbers[right]))
    bond_order = max(float(synthons.bond_order(left, right)), 0.20)
    radius_scale = max(
        (first.covalent_radius_angstrom + second.covalent_radius_angstrom) / 1.50,
        0.35,
    )
    depth = 0.080 * bond_order / math.sqrt(radius_scale)
    curvature = 0.35 * bond_order / (radius_scale * radius_scale)
    alpha = math.sqrt(curvature / (2.0 * depth))
    return {
        "atoms": [int(left), int(right)],
        "functional_form": "INVERSE_POWER_STRETCH",
        "d_e_hartree": float(depth),
        "r0_angstrom": float(distance),
        "exponent": float(alpha * distance),
        "alpha_per_angstrom": float(alpha),
        "initial_curvature_hartree_per_angstrom2": float(curvature),
        "source": "ZAFF_GFNFF_ANALOGOUS_COMPLETE_PERIODIC_TABLE_MORSE_PRIOR",
        "uncertainty_class": "PERIODIC_TRANSFER_REQUIRES_QM_REFINEMENT",
        "synthon_contributors": [
            {
                "types": [f"Z{numbers[left]}", f"Z{numbers[right]}"],
                "labels": [first.source, second.source],
                "weight": 1.0,
                "descriptor_distance": 0.0,
                "bond_order": bond_order,
            }
        ],
    }


def _periodic_angle_record(
    numbers,
    synthons,
    xyz,
    atoms3,
    types,
    *,
    coordination_number: int,
    curvature_scale: float = 1.0,
    theta_correction_radian: float = 0.0,
    environment_features: Sequence[float] = (),
    theta0_override_radian: float | None = None,
    local_reference_source: str = "ORACLE periodic local prior",
):
    left, center, right = (int(value) for value in atoms3)
    central = zaff_periodic_element_prior(int(numbers[center]))
    order_left = max(float(synthons.bond_order(left, center)), 0.20)
    order_right = max(float(synthons.bond_order(center, right)), 0.20)
    size_scale = max(central.covalent_radius_angstrom / 0.75, 0.35)
    force = (
        0.080
        * math.sqrt(order_left * order_right)
        / math.sqrt(size_scale)
        * float(curvature_scale)
    )
    # A periodic-table fallback must never propose fewer electron domains than
    # the actually perceived neighbours.  The distinction matters for
    # hypercoordinate and donor--acceptor structures (for example BH3NH3),
    # where a bond-order-only domain estimate can otherwise turn a tetrahedral
    # center into an artificial 180-degree bend.
    electron_domains = max(
        int(round(float(synthons.electron_domains(center)))),
        int(coordination_number),
    )
    theta_reference = math.radians(float(synthons.theta_ref(electron_domains)))
    if theta0_override_radian is not None:
        theta_reference = float(theta0_override_radian)
        if not 0.0 < theta_reference <= math.pi:
            raise ValueError("periodic local angle reference is outside (0, pi]")
    return {
        "atoms": [left, center, right],
        "types": list(types),
        "k_hartree_per_radian2": float(force),
        "theta0_radian": (
            theta_reference
            + (
                0.0
                if math.degrees(theta_reference) >= 175.0
                else float(theta_correction_radian)
            )
        ),
        "environment_features": [float(value) for value in environment_features],
        "radial_factors": [
            _radial_factor_record(synthons, xyz, left, center),
            _radial_factor_record(synthons, xyz, center, right),
        ],
        "source": (
            "ZAFF_COMPLETE_PERIODIC_TABLE_BEND_FROM_"
            + str(local_reference_source).replace(" ", "_").upper()
        ),
        "uncertainty_class": "PERIODIC_TRANSFER_REQUIRES_QM_REFINEMENT",
        "synthon_contributors": [
            {
                "type": f"Z{numbers[center]}:PERIODIC",
                "weight": 1.0,
                "descriptor_distance": 0.0,
                "source": central.source,
            }
        ],
    }


def _cartesian_angle_radian(
    coordinates_angstrom: np.ndarray, left: int, center: int, right: int
) -> float:
    xyz = np.asarray(coordinates_angstrom, dtype=float)
    first = xyz[int(left)] - xyz[int(center)]
    second = xyz[int(right)] - xyz[int(center)]
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1.0e-14:
        raise ValueError("periodic local angle reference contains a zero bond")
    cosine = float(np.dot(first, second) / denominator)
    return float(math.acos(np.clip(cosine, -1.0, 1.0)))


def _torsion_has_linear_flank(
    coordinates_angstrom: np.ndarray,
    atoms4: Sequence[int],
    *,
    linear_threshold_degrees: float = 175.0,
) -> bool:
    xyz = np.asarray(coordinates_angstrom, dtype=float)

    def cosine(left: int, center: int, right: int) -> float:
        first = xyz[int(left)] - xyz[int(center)]
        second = xyz[int(right)] - xyz[int(center)]
        denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
        if denominator <= 1.0e-14:
            return -1.0
        return float(np.dot(first, second) / denominator)

    cutoff = math.cos(math.radians(float(linear_threshold_degrees)))
    return (
        cosine(atoms4[0], atoms4[1], atoms4[2]) <= cutoff
        or cosine(atoms4[1], atoms4[2], atoms4[3]) <= cutoff
    )


def _is_linear_sp_center(numbers, synthons, graph, center: int) -> bool:
    """Recognize a two-coordinate sp center from its transferable bond orders.

    A high-order/low-order pair is the stable local signature of an alkyne or
    nitrile.  Requiring a genuinely triple-like member avoids classifying the
    two comparable double bonds of a cumulene with the same rule.
    """

    # The empirical bond-order thresholds below are calibrated for carbon.
    # Nitrogen, phosphorus and sulfur can show an equally asymmetric pair in
    # ordinary bent X--E=Y motifs, so they require their own angular priors.
    if int(numbers[int(center)]) != 6:
        return False
    neighbors = tuple(sorted(int(value) for value in graph.adjacency[int(center)]))
    if len(neighbors) != 2:
        return False
    orders = tuple(
        max(0.0, float(synthons.bond_order(int(center), neighbor)))
        for neighbor in neighbors
    )
    return max(orders) >= 2.20 and abs(orders[0] - orders[1]) >= 0.55


def _admissible_angle_prior(
    theta0_radian: float,
    *,
    linear_center: bool,
    electron_domains: int,
    coordination_number: int,
    theta_reference_radian: float,
) -> float | None:
    """Return a physical local prior when interpolation changes hybridization.

    Donor interpolation is retained inside the physically admissible basin.
    A near-linear result at a center with three or more electron domains is a
    hybridization error, rather than a transferable environmental correction.
    The electron-domain reference handles trigonal, pyramidal, tetrahedral and
    hypercoordinate centers uniformly.  Genuine two-coordinate sp carbon is
    recognized separately and remains exactly linear.
    """

    if bool(linear_center):
        return math.pi
    domains = int(electron_domains)
    coordination = int(coordination_number)
    if domains < max(coordination, 2):
        raise ValueError("electron domains cannot be smaller than coordination")
    theta0 = float(theta0_radian)
    reference = float(theta_reference_radian)
    if not (0.0 < theta0 <= math.pi and 0.0 < reference <= math.pi):
        raise ValueError("angle priors must lie in (0, pi]")
    if domains >= 3 and theta0 > math.radians(150.0):
        return reference
    # A two-coordinate center with two lone-pair domains may bend substantially,
    # but a sparse element-triplet correction must not collapse it into an
    # unrelated near-right-angle basin.  The dimensionless floor keeps the
    # prior continuous across the periodic table while leaving ordinary water,
    # chalcogen and amine corrections untouched.  An explicit ORACLE local
    # reference bypasses this fallback guard.
    if coordination == 2 and domains >= 4 and theta0 < 0.90 * reference:
        return 0.90 * reference
    return None


def _torsion_has_sp_flank(numbers, synthons, graph, atoms4: Sequence[int]) -> bool:
    return _is_linear_sp_center(
        numbers, synthons, graph, int(atoms4[1])
    ) or _is_linear_sp_center(
        numbers, synthons, graph, int(atoms4[2])
    )


def _positive_weight(value: float, label: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{label} prior weight must be finite and positive")
    return result


def _radial_factor_record(
    synthons,
    coordinates_angstrom: np.ndarray,
    left: int,
    right: int,
) -> dict[str, Any]:
    reference = float(
        np.linalg.norm(coordinates_angstrom[int(left)] - coordinates_angstrom[int(right)])
    )
    radius_sum = (
        float(synthons.covalent_radius_eff(int(left)))
        + float(synthons.covalent_radius_eff(int(right)))
    )
    taper_start, taper_cutoff = automatic_compact_support_radii(reference, radius_sum)
    return {
        "reference_distance_angstrom": reference,
        "covalent_radius_sum_angstrom": radius_sum,
        "taper_start_angstrom": taper_start,
        "taper_cutoff_angstrom": taper_cutoff,
        "support_mode": "COMPACT_C4_PLATEAU",
        "taper_policy": "NORMALIZED_BOND_ORDER_0.10_TO_0.01_C4_NONIC",
    }


def _compile_zaff0_hydrogen_bonds(
    atomic_numbers: Sequence[int],
    coordinates_angstrom: np.ndarray,
    bonded_pairs: Sequence[tuple[int, int]],
    synthons: Any,
    calibration: Mapping[str, Any] | Any,
) -> list[dict[str, Any]]:
    """Compile the transferable H-bond residual without dynamic topology.

    Every chemically eligible D--H/acceptor pair is serialized once.  Its
    energy remains continuous because activation is part of the analytic
    radial and angular form rather than a runtime contact decision.  Shared
    hydrogens promoted to the proton-transfer coordinate are excluded: their
    interaction belongs to the covalent transfer model.
    """

    if not isinstance(calibration, Mapping) or not bool(calibration.get("enabled", False)):
        return []
    default = calibration.get("default", {})
    pair_classes = calibration.get("pair_classes", {})
    intramolecular_pair_classes = calibration.get("intramolecular_pair_classes", {})
    if not (
        isinstance(default, Mapping)
        and isinstance(pair_classes, Mapping)
        and isinstance(intramolecular_pair_classes, Mapping)
    ):
        raise ValueError("ZAFF0 H-bond calibration must contain mapping records")
    plan = prepare_hydrogen_bond_recognition(
        atomic_numbers,
        bonded_pairs,
        selector_threshold=float(calibration.get("selector_threshold", 0.05)),
        minimum_angle_degrees=float(calibration.get("minimum_angle_degrees", 110.0)),
    )
    promoted = {
        int(hydrogen)
        for hydrogen, _left, _right in perceive_proton_transfer_bridges(
            atomic_numbers, coordinates_angstrom, bonded_pairs
        )
    }
    records: list[dict[str, Any]] = []
    contacts = plan.new_pair_list(skin_angstrom=0.0).perceive(coordinates_angstrom)
    for contact in contacts:
        donor = int(contact.donor)
        hydrogen = int(contact.hydrogen)
        acceptor = int(contact.acceptor)
        if hydrogen in promoted:
            continue
        key = f"{int(atomic_numbers[donor])}-{int(atomic_numbers[acceptor])}"
        parameters = (
            intramolecular_pair_classes.get(key, pair_classes.get(key, default))
            if contact.intramolecular
            else pair_classes.get(key, default)
        )
        if not isinstance(parameters, Mapping):
            raise ValueError(f"invalid ZAFF0 H-bond pair class {key!r}")
        depth_kcal = float(parameters.get("depth_kcal_per_mol", 0.0))
        if depth_kcal <= 0.0:
            continue
        reference = float(parameters.get("reference_distance_angstrom", 1.95))
        beta = float(parameters.get("beta_per_angstrom", 2.0))
        angular_power = int(parameters.get("angular_power", 4))
        if not (
            1.2 <= reference <= 3.2
            and 0.25 <= beta <= 6.0
            and 2 <= angular_power <= 12
            and depth_kcal <= 20.0
        ):
            raise ValueError(f"ZAFF0 H-bond pair class {key!r} is outside its domain")
        records.append(
            {
                    "schema": "matrix.zaff.hydrogen_bond_residual.v1",
                    "atoms": [int(donor), int(hydrogen), int(acceptor)],
                    "pair_class": key,
                    "intramolecular": bool(contact.intramolecular),
                    "reference_distance_angstrom": reference,
                    "beta_per_angstrom": beta,
                    "depth_hartree": depth_kcal * KCAL_MOL_TO_HARTREE,
                    "angular_power": angular_power,
                    "polynomial_coefficients_hartree_orders_3_plus": [
                        float(value) * KCAL_MOL_TO_HARTREE
                        for value in parameters.get(
                            "polynomial_coefficients_kcal_per_mol_orders_3_plus", ()
                        )
                    ],
                    "donor_support": _radial_factor_record(
                        synthons, coordinates_angstrom, donor, hydrogen
                    ),
                    "energy_partition": "RESIDUAL_AFTER_GAUSSIAN_ELECTROSTATICS_AND_EXPPE",
                    "dissociation_limit_hartree": 0.0,
                    "proton_transfer_policy": "EXCLUDE_PROMOTED_SHARED_HYDROGEN",
            }
        )
    return records


def _direct_charm_ring_coordinates(
    rings,
    coordinates_angstrom: np.ndarray,
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]]]:
    """Evaluate SMITH CHARM rows directly on ORACLE-perceived ordered cycles."""

    from matrix_chem import eval_primitive
    from matrix_smith import build_charm_ring_coordinates

    memberships: list[list[dict[str, Any]]] = [[] for _index in range(len(coordinates_angstrom))]
    records: list[dict[str, Any]] = []
    for ring_index, ring in enumerate(rings.rings):
        atoms = tuple(int(atom) for atom in ring.atoms)
        if len(atoms) < 5:
            continue
        rows = build_charm_ring_coordinates(
            atoms,
            coordinates_angstrom,
            prefix=f"Ring{ring_index + 1:04d}RPck",
        )
        component_values: list[float] = []
        component_names: list[str] = []
        serialized_rows: list[dict[str, Any]] = []
        for row in rows:
            value = float(
                sum(
                    float(coefficient) * float(eval_primitive(primitive, coordinates_angstrom))
                    for coefficient, primitive in row.terms
                )
            )
            component_values.append(value)
            component_names.append(str(row.name))
            serialized_rows.append(
                {
                    "name": str(row.name),
                    "family": "RING_PUCKER_COMPONENT",
                    "value_angstrom": value,
                    "terms": [
                        {
                            "coefficient": float(coefficient),
                            "function": str(primitive.kind),
                            "atoms_zero_based": [int(atom) for atom in primitive.atoms],
                        }
                        for coefficient, primitive in row.terms
                    ],
                    "diagnostic": str(row.diagnostic),
                }
            )
        amplitude = float(np.linalg.norm(component_values))
        record = {
            "ring_index": ring_index,
            "ring_atoms_zero_based": list(atoms),
            "model": "CHARM",
            "coordinate_owner": "SMITH",
            "cycle_perception_owner": "ORACLE",
            "coordinate_count": len(rows),
            "coordinates": serialized_rows,
            "amplitude_angstrom": amplitude,
        }
        records.append(record)
        membership = {
            "ring_index": ring_index,
            "coordinate_names": component_names,
            "component_values_angstrom": component_values,
            "amplitude_angstrom": amplitude,
            "coordinate_owner": "SMITH",
        }
        for atom in atoms:
            memberships[atom].append(dict(membership))
    return records, memberships


_GAFF_NONBONDED_PROTOTYPES: dict[str, tuple[int, float, float, float]] = {
    "c": (6, 3.0, 1.0, 0.45),
    "c1": (6, 2.0, 2.0, 0.00),
    "c2": (6, 3.0, 1.0, 0.00),
    "c3": (6, 4.0, 0.0, 0.00),
    "ca": (6, 3.0, 1.0, 0.00),
    "hc": (1, 1.0, 0.0, 0.05),
    "h1": (1, 1.0, 0.0, 0.10),
    "ha": (1, 1.0, 0.0, 0.05),
    "hn": (1, 1.0, 0.0, 0.25),
    "ho": (1, 1.0, 0.0, 0.35),
    "hp": (1, 1.0, 0.0, 0.20),
    "hs": (1, 1.0, 0.0, 0.15),
    "n": (7, 3.0, 1.0, -0.30),
    "n1": (7, 1.0, 2.0, -0.20),
    "n2": (7, 2.0, 1.0, -0.20),
    "n3": (7, 3.0, 0.0, -0.25),
    "n4": (7, 4.0, 0.0, 0.20),
    "na": (7, 3.0, 1.0, -0.15),
    "nb": (7, 2.0, 1.0, -0.20),
    "o": (8, 1.0, 1.0, -0.45),
    "oh": (8, 2.0, 0.0, -0.35),
    "os": (8, 2.0, 0.0, -0.30),
    "p2": (15, 2.0, 1.0, 0.00),
    "p3": (15, 3.0, 0.0, 0.00),
    "p4": (15, 3.0, 1.0, 0.35),
    "p5": (15, 4.0, 0.0, 0.50),
    "pb": (15, 2.0, 1.0, 0.00),
    "s": (16, 1.0, 1.0, -0.20),
    "s2": (16, 2.0, 1.0, 0.00),
    "s4": (16, 3.0, 1.0, 0.35),
    "s6": (16, 4.0, 0.0, 0.50),
    "sh": (16, 2.0, 0.0, -0.20),
    "ss": (16, 2.0, 0.0, 0.00),
    "sx": (16, 3.0, 1.0, 0.35),
    "sy": (16, 4.0, 0.0, 0.50),
}


_ANGLE_ENVIRONMENT_FEATURE_ORDER = (
    "mean_bond_order_minus_one",
    "bond_order_asymmetry",
    "coordination_minus_two",
    "lone_pair_domain_count",
    "terminal_mean_chi_minus_center_chi",
    "terminal_chi_asymmetry",
    "three_membered_ring",
    "four_membered_ring",
    "center_charge",
    "terminal_mean_charge",
    "terminal_charge_asymmetry",
    "terminal_other_coordination_mean_minus_one",
    "terminal_other_coordination_asymmetry",
    "terminal_other_hetero_fraction_mean",
    "terminal_other_hetero_fraction_asymmetry",
    "terminal_other_pi_excess_mean",
    "terminal_other_pi_excess_asymmetry",
    "five_membered_ring",
    "six_membered_ring",
    "fused_ring_angle",
    "center_other_coordination",
    "center_other_bond_order_mean_minus_one",
    "center_other_hetero_fraction",
    "center_other_chi_mean_minus_center_chi",
    "center_other_charge_mean_minus_center_charge",
    # Smooth second-order invariants.  A purely additive angle model cannot
    # distinguish, for example, a pi-rich two-coordinate centre from the same
    # bond-order signal at a hypercoordinate centre.  These products retain
    # continuous synthon interpolation while representing the coupled local
    # valence response without molecule-specific atom types.
    "mean_bond_order_x_coordination",
    "mean_bond_order_x_lone_pair_domains",
    "mean_bond_order_x_center_other_bond_order",
    "bond_order_asymmetry_x_terminal_chi_asymmetry",
    "coordination_x_lone_pair_domains",
    "coordination_x_center_other_hetero_fraction",
    "lone_pair_domains_x_terminal_mean_chi",
    "center_charge_x_lone_pair_domains",
    "center_charge_x_terminal_mean_charge",
    "terminal_coordination_mean_x_pi_excess_mean",
    "terminal_hetero_mean_x_pi_excess_mean",
    "terminal_chi_asymmetry_x_terminal_coordination_asymmetry",
    "three_membered_ring_x_coordination",
    "four_membered_ring_x_coordination",
    "five_membered_ring_x_center_other_bond_order",
    "six_membered_ring_x_center_other_bond_order",
    "fused_ring_x_center_other_coordination",
    "constant",
)


def _angle_environment_features(
    numbers: Sequence[int],
    charges: Sequence[float],
    synthons,
    graph,
    atoms3: Sequence[int],
    *,
    ring_size: int,
    ring_path_count: int,
) -> tuple[float, ...]:
    """Return local, orientation-independent descriptors for a valence angle."""

    left, center, right = (int(value) for value in atoms3)
    order_left = float(synthons.bond_order(left, center))
    order_right = float(synthons.bond_order(center, right))
    chi_left = zaff_periodic_element_prior(int(numbers[left])).electronegativity
    chi_center = zaff_periodic_element_prior(int(numbers[center])).electronegativity
    chi_right = zaff_periodic_element_prior(int(numbers[right])).electronegativity
    coordination = len(graph.adjacency[center])
    domains = max(int(synthons.electron_domains(center)), coordination)

    def terminal_environment(atom: int) -> tuple[float, float, float]:
        others = tuple(
            int(neighbor)
            for neighbor in graph.adjacency[atom]
            if int(neighbor) != center
        )
        if not others:
            return 0.0, 0.0, 0.0
        hetero_fraction = sum(int(numbers[item]) not in {1, 6} for item in others) / len(others)
        pi_excess = sum(
            max(0.0, float(synthons.bond_order(atom, item)) - 1.0)
            for item in others
        ) / len(others)
        return float(len(others)), float(hetero_fraction), float(pi_excess)

    left_environment = terminal_environment(left)
    right_environment = terminal_environment(right)
    environment_mean = tuple(
        0.5 * (left_value + right_value)
        for left_value, right_value in zip(left_environment, right_environment)
    )
    environment_asymmetry = tuple(
        abs(left_value - right_value)
        for left_value, right_value in zip(left_environment, right_environment)
    )
    center_others = tuple(
        int(neighbor)
        for neighbor in graph.adjacency[center]
        if int(neighbor) not in {left, right}
    )
    if center_others:
        center_other_bond_order = float(np.mean([
            float(synthons.bond_order(center, neighbor))
            for neighbor in center_others
        ]))
        center_other_hetero_fraction = float(np.mean([
            int(numbers[neighbor]) not in {1, 6} for neighbor in center_others
        ]))
        center_other_chi = float(np.mean([
            zaff_periodic_element_prior(int(numbers[neighbor])).electronegativity
            for neighbor in center_others
        ]))
        center_other_charge = float(np.mean([
            float(charges[neighbor]) for neighbor in center_others
        ]))
    else:
        center_other_bond_order = 1.0
        center_other_hetero_fraction = 0.0
        center_other_chi = float(chi_center)
        center_other_charge = float(charges[center])
    base = (
        0.5 * (order_left + order_right) - 1.0,
        abs(order_left - order_right),
        float(coordination - 2),
        float(domains - coordination),
        0.5 * (float(chi_left) + float(chi_right)) - float(chi_center),
        abs(float(chi_left) - float(chi_right)),
        1.0 if int(ring_size) == 3 else 0.0,
        1.0 if int(ring_size) == 4 else 0.0,
        float(charges[center]),
        0.5 * (float(charges[left]) + float(charges[right])),
        abs(float(charges[left]) - float(charges[right])),
        environment_mean[0],
        environment_asymmetry[0],
        environment_mean[1],
        environment_asymmetry[1],
        environment_mean[2],
        environment_asymmetry[2],
        1.0 if int(ring_size) == 5 else 0.0,
        1.0 if int(ring_size) == 6 else 0.0,
        1.0 if int(ring_path_count) > 1 else 0.0,
        float(len(center_others)),
        center_other_bond_order - 1.0,
        center_other_hetero_fraction,
        center_other_chi - float(chi_center),
        center_other_charge - float(charges[center]),
    )
    (
        mean_order,
        order_asymmetry,
        coordination_delta,
        lone_pair_domains,
        terminal_mean_chi,
        terminal_chi_asymmetry,
        ring3,
        ring4,
        center_charge,
        terminal_mean_charge,
        _terminal_charge_asymmetry,
        terminal_coordination_mean,
        terminal_coordination_asymmetry,
        terminal_hetero_mean,
        _terminal_hetero_asymmetry,
        terminal_pi_mean,
        _terminal_pi_asymmetry,
        ring5,
        ring6,
        fused_ring,
        center_other_coordination,
        center_other_order,
        center_other_hetero,
        _center_other_chi,
        _center_other_charge,
    ) = base
    nonlinear = (
        mean_order * coordination_delta,
        mean_order * lone_pair_domains,
        mean_order * center_other_order,
        order_asymmetry * terminal_chi_asymmetry,
        coordination_delta * lone_pair_domains,
        coordination_delta * center_other_hetero,
        lone_pair_domains * terminal_mean_chi,
        center_charge * lone_pair_domains,
        center_charge * terminal_mean_charge,
        terminal_coordination_mean * terminal_pi_mean,
        terminal_hetero_mean * terminal_pi_mean,
        terminal_chi_asymmetry * terminal_coordination_asymmetry,
        ring3 * coordination_delta,
        ring4 * coordination_delta,
        ring5 * center_other_order,
        ring6 * center_other_order,
        fused_ring * center_other_coordination,
    )
    return (*base, *nonlinear, 1.0)


def _angle_environment_correction(
    model: Mapping[str, Any],
    center_type: str,
    features: Sequence[float],
    *,
    center_mixture: Sequence[Mapping[str, float | str]] = (),
    angle_mixtures: Sequence[Sequence[Mapping[str, float | str]]] = (),
) -> float:
    """Evaluate the fitted smooth environment response for one angle."""

    vector = np.asarray(tuple(float(value) for value in features), dtype=float)
    if vector.shape != (len(_ANGLE_ENVIRONMENT_FEATURE_ORDER),) or np.any(~np.isfinite(vector)):
        raise ValueError("ZAFF0 angle environment descriptor is invalid")

    model_order = tuple(
        str(value)
        for value in model.get("feature_order", _ANGLE_ENVIRONMENT_FEATURE_ORDER[:11])
    )
    if len(set(model_order)) != len(model_order) or any(
        name not in _ANGLE_ENVIRONMENT_FEATURE_ORDER for name in model_order
    ):
        raise ValueError("ZAFF0 angle environment feature order is invalid")
    selected = vector[[
        _ANGLE_ENVIRONMENT_FEATURE_ORDER.index(name) for name in model_order
    ]]

    def coefficients(value: Any) -> np.ndarray:
        array = np.asarray(
            value if value is not None else np.zeros(len(model_order)), dtype=float
        )
        if array.shape != (len(model_order),) or np.any(~np.isfinite(array)):
            raise ValueError("ZAFF0 angle environment coefficients are invalid")
        return array

    global_coefficients = coefficients(model.get("global"))
    type_coefficients = coefficients(
        dict(model.get("by_center_type", {})).get(str(center_type))
    )
    donor_table = dict(model.get("by_center_donor_type", {}))
    donor_coefficients = np.zeros(len(model_order))
    donor_weight = 0.0
    for item in center_mixture:
        weight = float(item["weight"])
        donor_coefficients += weight * coefficients(
            donor_table.get(str(item["type"]))
        )
        donor_weight += weight
    if donor_weight > 1.0e-15:
        donor_coefficients /= donor_weight
    angle_coefficients = np.zeros(len(model_order))
    angle_table = dict(model.get("by_angle_donor_triplet", {}))
    if angle_mixtures:
        if len(angle_mixtures) != 3:
            raise ValueError("ZAFF0 angle response requires three synthon mixtures")
        for combination in product(*angle_mixtures):
            types = tuple(str(item["type"]) for item in combination)
            key = "|".join(min(types, tuple(reversed(types))))
            weight = math.prod(float(item["weight"]) for item in combination)
            angle_coefficients += weight * coefficients(angle_table.get(key))
    hierarchical_correction = float(selected @ (
        global_coefficients + type_coefficients + donor_coefficients
    ))
    triplet_correction = float(selected @ angle_coefficients)
    hierarchical_limit_degrees = float(
        model.get("maximum_hierarchical_correction_degrees", 5.0)
    )
    if not 0.0 < hierarchical_limit_degrees <= 20.0:
        raise ValueError("ZAFF0 hierarchical angle-response limit is invalid")
    hierarchical_limit = math.radians(hierarchical_limit_degrees)
    # Preserve the certified hierarchy exactly when no triplet response is
    # present.  The more resolved continuous correction has its own bounded
    # trust region so it cannot be hidden by saturation of the coarser model.
    return float(
        np.clip(
            hierarchical_correction,
            -hierarchical_limit,
            hierarchical_limit,
        )
        + np.clip(
            triplet_correction,
            -math.radians(4.0),
            math.radians(4.0),
        )
    )


def _smallest_angle_cycle_paths(
    graph,
    atoms3: Sequence[int],
    *,
    maximum_size: int,
) -> tuple[tuple[int, ...], ...]:
    """Return every shortest closure path for an angle, independent of a cycle basis."""

    left, center, right = (int(value) for value in atoms3)
    maximum_edges = int(maximum_size) - 2
    queue = deque(((left, (left,)),))
    shortest_edges: int | None = None
    paths: list[tuple[int, ...]] = []
    while queue:
        atom, path = queue.popleft()
        edges = len(path) - 1
        if shortest_edges is not None and edges >= shortest_edges:
            continue
        if edges >= maximum_edges:
            continue
        for neighbor in sorted(int(value) for value in graph.adjacency[atom]):
            if neighbor == center or neighbor in path:
                continue
            candidate = (*path, neighbor)
            candidate_edges = len(candidate) - 1
            if neighbor == right:
                if shortest_edges is None:
                    shortest_edges = candidate_edges
                if candidate_edges == shortest_edges:
                    paths.append(candidate)
                continue
            if shortest_edges is None or candidate_edges < shortest_edges:
                queue.append((neighbor, candidate))
    return tuple(sorted(set(paths)))


def _ring_contextual_mixture(
    mixture: Sequence[Mapping[str, float | str]],
    ring_size: int,
) -> tuple[dict[str, float | str], ...]:
    """Map acyclic donors to GAFF2 ring donors without changing weights."""

    mapping = _RING_CONTEXT_TYPES.get(int(ring_size), {})
    return tuple(
        {
            **dict(item),
            "type": mapping.get(str(item["type"]), str(item["type"])),
        }
        for item in mixture
    )


def _gaff_synthon_type_mixture(
    gaff: GaffParameterSet,
    atomic_number_value: int,
    coordination: float,
    pi_character: float,
    cm5_charge: float,
) -> tuple[dict[str, float | str], ...]:
    """Return continuous memberships in every element-compatible donor type."""

    candidate_types = tuple(
        atom_type
        for atom_type, prototype in _GAFF_NONBONDED_PROTOTYPES.items()
        if prototype[0] == int(atomic_number_value)
    )
    candidates = []
    for atom_type in candidate_types:
        prototype = _GAFF_NONBONDED_PROTOTYPES.get(atom_type)
        if prototype is None or prototype[0] != int(atomic_number_value):
            continue
        try:
            gaff.vdw_for(atom_type)
        except KeyError:
            continue
        distance = (
            ((float(coordination) - prototype[1]) / 0.75) ** 2
            + ((float(pi_character) - prototype[2]) / 0.60) ** 2
            + ((float(cm5_charge) - prototype[3]) / 0.35) ** 2
        )
        candidates.append((distance, atom_type))
    if not candidates:
        return ()
    minimum = min(item[0] for item in candidates)
    # Descriptor distances are already squared and normalized.  A localized
    # continuous kernel preserves interpolation near a typing boundary while
    # preventing remote hybridizations (notably sp2 donors for a true sp
    # center) from shifting the transferable equilibrium geometry.
    raw = [
        math.exp(-_SYNTHON_DONOR_KERNEL_EXPONENT * (item[0] - minimum))
        for item in candidates
    ]
    total = sum(raw)
    weights = [value / total for value in raw]
    return tuple(
        {
            "type": item[1],
            "weight": float(weight),
            "descriptor_distance": float(item[0]),
        }
        for weight, item in zip(weights, candidates, strict=True)
    )


def _interpolate_gaff_nonbonded(
    gaff: GaffParameterSet,
    mixture: Sequence[Mapping[str, float | str]],
) -> tuple[tuple[float, float], list[dict[str, float | str]]]:
    contributions = [dict(item) for item in mixture]
    if not contributions:
        raise KeyError("GAFF has no element-compatible nonbonded donor")
    parameters = [gaff.vdw_for(str(item["type"])) for item in contributions]
    rmin_half = sum(
        float(item["weight"]) * parameter.rmin_half_angstrom
        for item, parameter in zip(contributions, parameters, strict=True)
    )
    epsilon = sum(
        float(item["weight"]) * parameter.epsilon_kcal_per_mol
        for item, parameter in zip(contributions, parameters, strict=True)
    )
    return (float(rmin_half), float(epsilon)), contributions


def _interpolate_gaff_angle(
    gaff: GaffParameterSet,
    mixtures: Sequence[Sequence[Mapping[str, float | str]]],
):
    candidates = []
    for combination in product(*mixtures):
        types = tuple(str(item["type"]) for item in combination)
        weight = math.prod(float(item["weight"]) for item in combination)
        try:
            parameter = gaff.angle(*types)
        except (KeyError, ValueError):
            continue
        candidates.append((weight, types, parameter))
    total = sum(item[0] for item in candidates)
    if total <= 0.0:
        raise KeyError("no GAFF angle donor combination is available")
    normalized = [(weight / total, types, parameter) for weight, types, parameter in candidates]
    prototype = normalized[0][2]
    parameter = type(prototype)(
        prototype.types,
        sum(
            weight * item.force_constant_kcal_per_mol_radian2 for weight, _types, item in normalized
        ),
        sum(weight * item.equilibrium_degrees for weight, _types, item in normalized),
    )
    contributors = [
        {"types": list(types), "weight": float(weight)} for weight, types, _item in normalized
    ]
    return parameter, contributors


def _load_zaff0_local_refit() -> dict[str, Any]:
    """Load the versioned transferable local correction, if installed.

    The environment override is used only by the train/validation workflow.
    Production uses the hash-tracked resident file.  Missing data mean an
    exactly zero correction, preserving the published donor libraries.
    """

    override = os.environ.get(_ZAFF0_LOCAL_REFIT_ENV, "").strip()
    if override:
        return _read_zaff0_local_refit(str(Path(override).expanduser().resolve()))
    resident = Path(__file__).with_name("data") / "zaff0_local_refit.json"
    return _read_zaff0_local_refit(str(resident)) if resident.is_file() else {}


@lru_cache(maxsize=8)
def _read_zaff0_local_refit(path: str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text())
    if payload.get("schema") != "matrix.zaff0.local_refit.v1":
        raise ValueError("ZAFF0 local-refit file has an unsupported schema")
    return payload


def _mixture_refit_correction(
    coefficients: Mapping[str, Any],
    mixtures: Sequence[Sequence[Mapping[str, float | str]]],
) -> float:
    """Contract a sparse correction table with continuous type mixtures."""

    correction = 0.0
    for combination in product(*mixtures):
        types = tuple(str(item["type"]) for item in combination)
        reverse = tuple(reversed(types))
        key = "|".join(min(types, reverse))
        value = coefficients.get(key)
        if value is None:
            continue
        correction += math.prod(float(item["weight"]) for item in combination) * float(value)
    return float(correction)


__all__ = [
    "ZAFF_FAST_RIGID_TORSIONAL_ZOOM",
    "ZAFF_SEED_MODEL_SCHEMA",
    "ZAFF_SEED_PRIOR_SCHEMA",
    "ZaffSeedCoverageError",
    "assemble_fragment_cm5_charges",
    "build_zaff_seed_force_field",
    "compile_zaff_seed_model",
    "zaff_seed_full_fit_priors",
]


def _gfnff_periodic_bond_record(numbers, synthons, left, right, distance, *, charges=None):
    """Transfer GFN-FF element/context priors, then retain ZAFF radial form."""

    if max(int(numbers[left]), int(numbers[right])) <= 103:
        from matrix_zaff.gfnff_bonded_parameters import bonded_bond_parameters, VERSION

        parameters = bonded_bond_parameters(
            int(numbers[left]), int(numbers[right]),
            len(synthons.neighbors[left]), len(synthons.neighbors[right]),
            bond_order=float(synthons.bond_order(left, right)),
            charge_i=float(synthons.charge(left) if charges is None else charges[left]),
            charge_j=float(synthons.charge(right) if charges is None else charges[right]),
        )
        record = _gfnff_inverse_power_bond_record({
            "atoms": [int(left), int(right)], **parameters,
            "source": VERSION, "uncertainty_class": "SOURCE_TRANSFER_REQUIRES_QM_VALIDATION",
            "input_geometry_distance_angstrom": float(distance),
        })
        record.update(library_prior_form="GFNFF_GAUSSIAN",
                      derivative_preservation="GFNFF_DEPTH_R0_K2")
        return record

    first = zaff_periodic_element_prior(int(numbers[left]))
    second = zaff_periodic_element_prior(int(numbers[right]))
    bond_order = max(float(synthons.bond_order(left, right)), 0.20)
    radius_scale = max(
        (first.covalent_radius_angstrom + second.covalent_radius_angstrom) / 1.50,
        0.35,
    )
    depth = 0.080 * bond_order / math.sqrt(radius_scale)
    curvature = 0.35 * bond_order / (radius_scale * radius_scale)
    alpha = math.sqrt(curvature / (2.0 * depth))
    record = {
        "atoms": [int(left), int(right)],
        "d_e_hartree": float(depth),
        "r0_angstrom": float(distance),
        "alpha_per_angstrom": float(alpha),
        "initial_curvature_hartree_per_angstrom2": float(curvature),
        "source": "ZAFF_GFNFF_ANALOGOUS_COMPLETE_PERIODIC_TABLE_MORSE_PRIOR",
        "uncertainty_class": "PERIODIC_TRANSFER_REQUIRES_QM_REFINEMENT",
        "synthon_contributors": [
            {
                "types": [f"Z{numbers[left]}", f"Z{numbers[right]}"],
                "labels": [first.source, second.source],
                "weight": 1.0,
                "descriptor_distance": 0.0,
                "bond_order": bond_order,
            }
        ],
    }
    return _gfnff_inverse_power_bond_record(record)


def _gfnff_inverse_power_bond_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Translate a library Morse prior to the permanent ZAFF bond form."""

    result = dict(record)
    potential = inverse_power_stretch_from_morse_prior(
        float(result["d_e_hartree"]),
        float(result["r0_angstrom"]),
        float(result["alpha_per_angstrom"]),
    )
    result.update(
        {
            "functional_form": "INVERSE_POWER_STRETCH",
            "depth_hartree": float(potential.depth),
            "exponent": float(potential.exponent),
            "asymptotic_depth_hartree": float(result["d_e_hartree"]),
            "library_prior_form": "MORSE",
            "zaff_radial_variable": "rho=(r0/r)^p",
            "derivative_preservation": "MORSE_K2",
        }
    )
    return result


def _gfnff_periodic_angle_record(numbers, synthons, xyz, atoms3, types, theta0, *, charges=None):
    left, center, right = (int(value) for value in atoms3)
    if max(int(numbers[index]) for index in atoms3) <= 103:
        from matrix_zaff.gfnff_bonded_parameters import bonded_angle_parameters, VERSION

        u, v = xyz[left]-xyz[center], xyz[right]-xyz[center]
        observed = math.acos(float(np.clip((u @ v)/(np.linalg.norm(u)*np.linalg.norm(v)), -1., 1.)))
        parameters = bonded_angle_parameters(
            *(int(numbers[index]) for index in atoms3), len(synthons.neighbors[center]),
            theta0_radian=float(theta0), observed_angle_radian=observed,
            charges=tuple(float(synthons.charge(index) if charges is None else charges[index])
                          for index in atoms3),
        )
        return {"atoms": [left, center, right], "types": list(types), **parameters,
            "radial_factors": [_radial_factor_record(synthons, xyz, left, center),
                               _radial_factor_record(synthons, xyz, center, right)],
            "source": VERSION, "uncertainty_class": "SOURCE_TRANSFER_REQUIRES_QM_VALIDATION",
            "derivative_preservation": "GFNFF_LOCAL_ANGULAR_K2_BEFORE_ZAFF_RADIAL_DAMPING"}

    central = zaff_periodic_element_prior(int(numbers[center]))
    order_left = max(float(synthons.bond_order(left, center)), 0.20)
    order_right = max(float(synthons.bond_order(center, right)), 0.20)
    size_scale = max(central.covalent_radius_angstrom / 0.75, 0.35)
    force = 0.080 * math.sqrt(order_left * order_right) / math.sqrt(size_scale)
    return {
        "atoms": [left, center, right],
        "types": list(types),
        "k_hartree_per_radian2": float(force),
        "theta0_radian": theta0,
        "radial_factors": [
            _radial_factor_record(synthons, xyz, left, center),
            _radial_factor_record(synthons, xyz, center, right),
        ],
        "source": "ZAFF_GFNFF_ANALOGOUS_COMPLETE_PERIODIC_TABLE_BEND_PRIOR",
        "uncertainty_class": "PERIODIC_TRANSFER_REQUIRES_QM_REFINEMENT",
        "synthon_contributors": [
            {
                "type": f"Z{numbers[center]}:PERIODIC",
                "weight": 1.0,
                "descriptor_distance": 0.0,
                "source": central.source,
            }
        ],
    }
