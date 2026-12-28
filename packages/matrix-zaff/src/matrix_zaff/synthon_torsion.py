"""GFN-FF-derived torsional priors compiled onto immutable synthon types."""

from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from typing import Mapping, Sequence

import numpy as np

from .gfnff_nonbonded import GFNFFParameterBundle, load_gfnff_parameter_bundle
from .levels import zaff_synthon_type_thresholds
from .periodic_parameters import (
    extend_periodic_atomic_series,
    zaff_periodic_element_prior,
)
from .synthon_nonbonded import SynthonDescriptor


ZAFF_SYNTHON_TORSION_SCHEMA = "matrix.zaff.synthon_torsion.v1"
BOHR_TO_ANGSTROM = 0.529177210903
GFNFF_TORSION_DAMPING_SCALE = 0.505
GFNFF_SP3_MINIMUM_ELECTRON_DOMAINS = 2.5


def _gfnff_to_zaff_phase(periodicity: int, phi0: float) -> float:
    """Convert xTB's torsion convention to the ZAFF primitive convention."""

    order = int(periodicity)
    return float((order * float(phi0) - order * math.pi - math.pi) % (2.0 * math.pi))


def _gfnff_reference_torsion_damping(
    numbers: Sequence[int],
    coordinates_angstrom: Sequence[Sequence[float]] | np.ndarray,
    bundle: GFNFFParameterBundle,
) -> float:
    """Return xTB 6.7.1's three-bond torsion damping at a rigid reference."""

    xyz = np.asarray(coordinates_angstrom, dtype=float)
    if xyz.shape != (4, 3) or np.any(~np.isfinite(xyz)):
        raise ValueError("torsion reference coordinates must have shape (4, 3)")
    xyz_bohr = xyz / BOHR_TO_ANGSTROM
    radii = _extended_covalent_radii()
    damping = 1.0
    for index in range(3):
        distance_squared = float(np.sum((xyz_bohr[index] - xyz_bohr[index + 1]) ** 2))
        radius_sum = float(
            radii[numbers[index] - 1]
            + radii[numbers[index + 1] - 1]
        )
        cutoff_squared = GFNFF_TORSION_DAMPING_SCALE * radius_sum**2
        ratio = (distance_squared / cutoff_squared) ** 2
        damping *= 1.0 / (1.0 + ratio)
    return float(damping)


def synthon_type_key(
    descriptor: SynthonDescriptor,
    thresholds: Sequence[float] | None = None,
) -> str:
    """Return a stable discrete key from the complete intrinsic synthon."""

    scale = np.asarray(
        zaff_synthon_type_thresholds() if thresholds is None else thresholds,
        dtype=float,
    )
    values = np.asarray(descriptor.values, dtype=float)
    if scale.shape != values.shape or np.any(~np.isfinite(scale)) or np.any(scale <= 0.0):
        raise ValueError("synthon torsion thresholds do not match the descriptor")
    bins = np.rint(values / scale).astype(np.int64).tolist()
    encoded = json.dumps(
        [int(descriptor.atomic_number), *bins],
        separators=(",", ":"),
    ).encode("ascii")
    return f"S{int(descriptor.atomic_number)}-{hashlib.sha256(encoded).hexdigest()[:16]}"


def compile_gfnff_synthon_torsion(
    descriptors: Sequence[SynthonDescriptor],
    atoms: Sequence[int],
    *,
    central_bond_order: float,
    reference_coordinates_angstrom: Sequence[Sequence[float]] | np.ndarray,
    ring_size: int = 0,
    parameter_bundle: GFNFFParameterBundle | None = None,
    torsion_rule: Mapping[str, object] | None = None,
    construction_policy: str = "oracle-chemical",
    cyclic_central_bond: bool = False,
) -> dict[str, object] | None:
    """Compile one GFN-FF torsional prior into a four-synthon lookup record.

    The default ``oracle-chemical`` retains ARCHITECT's canonical construction.
    ``gfnff-neutral`` explicitly selects the preserved 19040caa5 procedure;
    it cannot be combined with an ORACLE chemical rule. Both serialize into
    the existing torsion runtime without changing the ZAFF level hierarchy.

    GFN-FF's charge, coordination and element factors are evaluated once from
    the complete intrinsic descriptors.  The serialized runtime parameter is
    thereafter selected only by the four fixed synthon keys; no geometry- or
    noncovalent-contact-dependent retyping or charge/CN rescaling is allowed.
    """

    if construction_policy == "gfnff-neutral":
        if torsion_rule is not None:
            raise ValueError("gfnff-neutral cannot be combined with an ORACLE torsion rule")
        from ._retained_synthon_torsion import compile_gfnff_synthon_torsion as retained_compile

        record = retained_compile(
            descriptors, atoms, central_bond_order=central_bond_order,
            reference_coordinates_angstrom=reference_coordinates_angstrom,
            ring_size=ring_size, cyclic_central_bond=cyclic_central_bond,
            parameter_bundle=parameter_bundle,
        )
        if record is not None:
            record["construction_policy"] = construction_policy
            record["construction_reference"] = "19040caa5"
        return record
    if construction_policy != "oracle-chemical":
        raise ValueError(f"unknown torsion construction policy: {construction_policy!r}")
    if cyclic_central_bond:
        raise ValueError("oracle-chemical uses the frozen torsion_rule and ring_size")

    indices = tuple(int(value) for value in atoms)
    if len(indices) != 4 or len(set(indices)) != 4:
        raise ValueError("a synthon torsion requires four distinct atoms")
    if min(indices) < 0 or max(indices) >= len(descriptors):
        raise ValueError("synthon torsion atom index is out of range")
    selected = tuple(descriptors[index] for index in indices)
    bundle = load_gfnff_parameter_bundle() if parameter_bundle is None else parameter_bundle
    numbers = tuple(item.atomic_number for item in selected)
    if min(numbers) < 1 or max(numbers) > 118:
        raise ValueError("ZAFF torsional priors require real elements Z=1--118")
    central_parameters, terminal_parameters = _extended_torsion_parameters()

    left, central_left, central_right, right = selected
    z_left, z_central_left, z_central_right, z_right = numbers
    q_central_left = float(central_left.values[0])
    q_central_right = float(central_right.values[0])
    coordination_left = max(float(left.values[1]), 1.0e-8)
    coordination_right = max(float(right.values[1]), 1.0e-8)
    pi_left = float(left.values[9])
    pi_central_left = float(central_left.values[9])
    pi_central_right = float(central_right.values[9])
    pi_right = float(right.values[9])

    central_factor = float(central_parameters[z_central_left - 1]) * float(
        central_parameters[z_central_right - 1]
    )
    terminal_factor = float(terminal_parameters[z_left - 1]) * float(
        terminal_parameters[z_right - 1]
    )
    if z_left == 7 and pi_left < 0.20:
        terminal_factor *= 0.5
    if z_right == 7 and pi_right < 0.20:
        terminal_factor *= 0.5
    terminal_factor *= (coordination_left * coordination_right) ** -0.14
    charge_factor = 1.0 + 12.0 * abs(q_central_left * q_central_right)
    reference_damping = _gfnff_reference_torsion_damping(
        numbers,
        reference_coordinates_angstrom,
        bundle,
    )

    from matrix_chem.topology.torsion_policy import (
        torsion_chemical_rule, saturated_torsion_center, TORSION_CHEMICAL_POLICY_SCHEMA)
    if torsion_rule is None:
        # Compatibility for direct prior compilation from frozen descriptors.
        # Production ARCHITECT supplies ORACLE's record explicitly below.
        rule=torsion_chemical_rule((z_central_left,z_central_right),
            (central_left.values[1],central_right.values[1]),
            (central_left.values[2],central_right.values[2]),
            (pi_central_left,pi_central_right),
            central_bond_order=central_bond_order,ring_size=ring_size)
        rule['terminal_saturated_centres']=[saturated_torsion_center(d.values[1],d.values[2],d.values[9]) for d in (left,right)]
        rule['atoms']=list(indices)
    else:
        rule=dict(torsion_rule)
        if (rule.get('schema')!=TORSION_CHEMICAL_POLICY_SCHEMA or rule.get('owner')!='ORACLE'
                or sorted(rule['central_atomic_numbers'])!=sorted((z_central_left,z_central_right))
                or abs(float(rule['central_bond_order'])-float(central_bond_order))>1.e-12
                or int(rule['ring_size'])!=int(ring_size)
                or rule.get('central_bond')!=sorted(indices[1:3])
                or rule.get('atoms')!=list(indices)
                or len(rule.get('terminal_saturated_centres',()))!=2):
            raise ValueError('ZAFF torsion rule differs from the frozen ORACLE central bond')
    pi_factor=float(rule['pi_weight'])
    ring=int(rule['ring_size'])
    sp3_left,sp3_right=map(bool,rule['saturated_centres'])
    sigma_factor = 1.0
    phi0 = math.pi
    periodicity = int(rule["sigma_periodicity"])
    # The sigma rotor is classified by the already perceived synthons.
    # Fractional Mayer orders must not change its integer Fourier order.
    if ring in {3, 4, 5, 6}:
        phi0, sigma_factor = {
            3: (0.0, 0.3),
            4: (math.pi / 6.0, 1.0),
            5: (math.pi / 6.0, 1.5),
            6: (math.pi / 3.0, 5.7),
        }[ring]
    if ring == 0 and sp3_left and sp3_right:
        pnictogens = {7, 15, 33, 51, 83, 115}
        chalcogens = {8, 16, 34, 52, 84, 116}
        central_pair = {z_central_left, z_central_right}
        if z_central_left in pnictogens and z_central_right in pnictogens:
            phi0, sigma_factor = math.pi / 3.0, 3.0
        elif (
            (z_central_left in pnictogens and z_central_right in chalcogens)
            or (z_central_left in chalcogens and z_central_right in pnictogens)
        ):
            phi0, sigma_factor = math.pi / 2.0, 1.0
            if min(central_pair) >= 15:
                sigma_factor = 20.0
        elif z_central_left in chalcogens and z_central_right in chalcogens:
            phi0, sigma_factor = math.pi / 2.0, 5.0
            if min(central_pair) >= 16:
                sigma_factor = 25.0

    common_factor = charge_factor * central_factor * terminal_factor
    sigma_weight = 1.0-pi_factor
    source_amplitude = sigma_factor * sigma_weight * common_factor
    amplitude = source_amplitude * reference_damping
    terms: list[dict[str, float | int | str]] = []
    if amplitude != 0.0:
        terms.append(
            {
                "amplitude_hartree": float(amplitude),
                "periodicity": int(periodicity),
                "phase_radian": _gfnff_to_zaff_phase(periodicity, phi0),
                "channel": "sigma",
            }
        )
    # Keep a distinct twofold pi channel. Its weight is continuous in the
    # supplied bond order; a single bond with Mayer order 1+epsilon remains
    # the same sigma rotor. At the double-bond limit the pi channel dominates.
    pi_source_amplitude = (0.55 + 10.0*1.18)*pi_factor*common_factor
    pi_amplitude = pi_source_amplitude*reference_damping
    if pi_amplitude != 0.0:
        pi_period=int(rule["pi_periodicity"])
        terms.append(dict(amplitude_hartree=float(pi_amplitude),periodicity=pi_period,
            phase_radian=_gfnff_to_zaff_phase(pi_period,math.pi),channel="pi"))

    # The optional GFN-FF rot=1 correction requires all four atoms to
    # carry ORACLE's saturated-centre evidence. Hydrogen cannot acquire that
    # label merely because its pi descriptor vanishes.
    terminal_sp3_left,terminal_sp3_right=map(bool,rule["terminal_saturated_centres"])
    all_sp3 = sp3_left and sp3_right and terminal_sp3_left and terminal_sp3_right
    if all_sp3 and ring == 0:
        extra = -0.90
        if 7 in (z_central_left, z_central_right):
            extra = 0.70
        if 8 in (z_central_left, z_central_right):
            extra = -2.00
        extra_source_amplitude = extra * sigma_weight * common_factor
        extra_amplitude = extra_source_amplitude * reference_damping
        if extra_amplitude != 0.0:
            terms.append(
                {
                    "amplitude_hartree": float(extra_amplitude),
                    "periodicity": 1,
                    "phase_radian": _gfnff_to_zaff_phase(1, math.pi),
                    "channel": "sigma_rot1",
                }
            )
    periodic_fallback = False
    if not terms:
        periodic_fallback = True
        first_prior = zaff_periodic_element_prior(z_central_left)
        second_prior = zaff_periodic_element_prior(z_central_right)
        periodic_depth = math.sqrt(
            first_prior.vdw_well_depth_kcal_per_mol
            * second_prior.vdw_well_depth_kcal_per_mol
        ) / 627.5094740631
        amplitude = max(0.10 * periodic_depth * reference_damping, 1.0e-8)
        terms.append(
            {
                "amplitude_hartree": float(amplitude),
                "periodicity": int(periodicity),
                "phase_radian": _gfnff_to_zaff_phase(periodicity, phi0),
                "channel": "sigma_fallback",
            }
        )

    return {
        "schema": ZAFF_SYNTHON_TORSION_SCHEMA,
        "construction_policy": construction_policy,
        "atoms": list(indices),
        "synthon_types": [synthon_type_key(item) for item in selected],
        "terms": terms,
        "source": (
            "ZAFF complete-periodic-table torsional prior for a vanishing native GFN-FF amplitude"
            if periodic_fallback
            else (
                "xTB 6.7.1 GFN-FF torsional construction compiled onto complete ZAFF synthons"
                if max(numbers) <= len(bundle.torsion_central)
                else "ZAFF periodic-table extension of the GFN-FF-analogous torsional construction"
            )
        ),
        "runtime_parameterization": "FOUR_SYNTHON_LOOKUP_NO_SEPARATE_CHARGE_OR_COORDINATION_SCALING",
        "central_bond_order": float(central_bond_order),
        "sigma_periodicity_source": str(rule["owner"]),
        "torsion_chemical_rule": rule,
        "central_coordination": [float(central_left.values[1]), float(central_right.values[1])],
        "ring_size": ring,
        "source_components": {
            "charge_factor": float(charge_factor),
            "central_atomic_factor": float(central_factor),
            "terminal_atomic_and_coordination_factor": float(terminal_factor),
            "pi_factor": float(pi_factor),
            "gfnff_reference_radial_damping": float(reference_damping),
            "undamped_primary_amplitude_hartree": float(source_amplitude+pi_source_amplitude),
            "sigma_weight": float(sigma_weight),
            "undamped_sigma_amplitude_hartree": float(source_amplitude),
            "undamped_pi_amplitude_hartree": float(pi_source_amplitude),
        },
    }


@lru_cache(maxsize=1)
def _extended_covalent_radii() -> np.ndarray:
    values = extend_periodic_atomic_series(
        load_gfnff_parameter_bundle().covalent_radii_bohr
    )
    values.setflags(write=False)
    return values


@lru_cache(maxsize=1)
def _extended_torsion_parameters() -> tuple[np.ndarray, np.ndarray]:
    bundle = load_gfnff_parameter_bundle()
    central = extend_periodic_atomic_series(bundle.torsion_central, positive=False)
    terminal = extend_periodic_atomic_series(bundle.torsion_terminal, positive=False)
    central.setflags(write=False)
    terminal.setflags(write=False)
    return central, terminal


__all__ = [
    "ZAFF_SYNTHON_TORSION_SCHEMA",
    "compile_gfnff_synthon_torsion",
    "synthon_type_key",
]
