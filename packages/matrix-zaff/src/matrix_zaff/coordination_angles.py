"""Frozen donor-coordination angular priors; candidates, not QM-qualified.

CM5 electrostatics are independent of this neutral bonded construction.
The rational distance factor follows GFN-FF gfnffdampa (atcuta=0.595).
Donor geometry is an explicit ZAFF valence-class mapping, not source Hückel.
"""
from dataclasses import dataclass
import math

from matrix_chem.topology.metals import is_metal_atomic_number
from .bonded import BondOrderDampedAnglePotential, BondOrderRadialFactor, ScalarDerivatives
from .gfnff_bonded_parameters import bonded_angle_parameters
from .gfnff_nonbonded import load_gfnff_parameter_bundle

COORDINATION_ANGLE_FORM = "ZAFF_DONOR_COORDINATION_RATIONAL.v1"


@dataclass(frozen=True)
class RationalAngleRadialFactor:
    """Unnormalized 1/(1+(r/c)^4), with c in Angstrom."""
    cutoff_angstrom: float

    def __post_init__(self):
        if not math.isfinite(self.cutoff_angstrom) or self.cutoff_angstrom <= 0.:
            raise ValueError("angle radial cutoff must be finite and positive")

    def derivatives(self, distance):
        if not math.isfinite(distance) or distance <= 0.:
            raise ValueError("angle bond distance must be finite and positive")
        x = distance / self.cutoff_angstrom
        inverse = 1. / (1. + x**4)
        return ScalarDerivatives(
            inverse,
            -4. * x**3 * inverse**2 / self.cutoff_angstrom,
            (-12. * x**2 * inverse**2 + 32. * x**6 * inverse**3)
            / self.cutoff_angstrom**2,
        )

    def value(self, distance):
        return self.derivatives(distance).value


def compile_donor_coordination_angle(numbers, atoms, neighbors, *, donor_pi_occupancy):
    """Resolve non-linear O/N/P/S donors with metal terminal(s), Z<=103.

    The ligand's pi occupancy excludes metal edges. Unsupported hypervalent
    and linear/multiple-pi donors retain the existing compiler path.
    No observed angle, CM5 charge or reference distance sets these parameters.
    """
    left, center, right = (int(numbers[i]) for i in atoms)
    cn = len(neighbors)
    pi = float(donor_pi_occupancy)
    if not math.isfinite(pi) or pi < 0.:
        raise ValueError("donor pi occupancy must be finite and nonnegative")
    if (center not in (7, 8, 15, 16) or max(left, center, right) > 103
            or not any(is_metal_atomic_number(z) for z in (left, right))
            or not 2 <= cn <= 4 or pi >= 1.8):
        return None
    # Explicit, molecule-independent donor classes; no pair-average domain angle.
    theta = 2. * math.pi / 3. if pi >= .20 else math.acos(-1. / 3.)
    parameters = bonded_angle_parameters(
        left, center, right, cn, theta0_radian=theta,
        observed_angle_radian=theta, charge_model="CM5",
    )
    radii = load_gfnff_parameter_bundle().covalent_radii_bohr
    factors = [{"cutoff_angstrom": math.sqrt(.595) *
                float(radii[a-1] + radii[b-1]) * .529177210903}
               for a, b in ((left, center), (center, right))]
    return {
        "atoms": list(atoms), **parameters,
        "functional_form": COORDINATION_ANGLE_FORM,
        "radial_factors": factors,
        "geometry_policy": "NONMETAL_PI_TRIGONAL_ELSE_TETRAHEDRAL_DONOR",
        "donor_pi_occupancy_nonmetal": pi,
        "radial_policy": "GFNFF_ATCUTA_0.595_UNNORMALIZED",
        "source": "GFNFF_ELEMENT_AMPLITUDE_AND_DAMPING_ZAFF_DONOR_GEOMETRY",
        "uncertainty_class": "SOURCE_TRANSFER_REQUIRES_QM_VALIDATION",
        "derivative_preservation": "UNDAMPED_ANGULAR_K2_NO_REFERENCE_RENORMALIZATION",
    }


def seed_angle_potential(record):
    form = record.get("functional_form")
    if form == COORDINATION_ANGLE_FORM:
        factors = tuple(RationalAngleRadialFactor(float(r["cutoff_angstrom"]))
                        for r in record["radial_factors"])
    elif form is None:
        factors = tuple(BondOrderRadialFactor(
            float(r["reference_distance_angstrom"]), float(r["covalent_radius_sum_angstrom"]))
            for r in record["radial_factors"])
    else:
        raise ValueError(f"unsupported ZAFF angle functional form: {form}")
    if len(factors) != 2:
        raise ValueError("angles require exactly two radial factors")
    return BondOrderDampedAnglePotential(
        2. * float(record["k_hartree_per_radian2"]),
        float(record["theta0_radian"]), *factors,
    )


def python_angle_records(model, accelerated):
    # The existing native local-valence arrays encode exponential factors only.
    # Evaluate rational records once on the analytic Python path for every backend.
    return tuple(r for r in model["angles"]
                 if not accelerated or r.get("functional_form") == COORDINATION_ANGLE_FORM)
