"""Versioned La--Lu source priors adapted to the ZAFF model contract.

Fitted GFN-FF bond radii are not physical covalent/van der Waals radii.
Only the missing bonded prior uses them, at a frozen intrinsic coordination.
CM5 charges, synthon types, Exp-PE, and the declared topology stay independent
of GFN-FF EEQ and its charge-dependent Ln--H neighbor-list rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
from importlib.resources import files
import json
from math import isfinite


LANTHANIDE_REFERENCE_SCHEMA = "matrix.zaff.lanthanide_reference.v1"
LANTHANIDE_PRIOR_VERSION = "ZAFF_XTB_6_8_0_LANTHANIDE_BOND_PRIOR.v1"
BOHR_TO_ANGSTROM = 0.529177210903


@lru_cache(maxsize=1)
def _reference_payload():
    raw = files("matrix_zaff").joinpath("data/lanthanides_xtb680.json").read_bytes()
    data = json.loads(raw)
    if data["schema"] != LANTHANIDE_REFERENCE_SCHEMA:
        raise ValueError("unsupported ZAFF lanthanide source data")
    return data, hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class LanthanideEEQParameters:
    """Element-level source coefficients, before molecular GFN-FF corrections.

    ``chi`` has the upstream positive convention: the resident EEQ right-hand
    side uses ``-chi + shifts + cnf*sqrt(CN)``. ``alp`` is a Gaussian width,
    not its square and not an atomic polarizability.
    """

    atomic_number: int
    chi: float
    gam: float
    cnf: float
    alp: float
    source_version: str


def lanthanide_eeq_parameters(
    atomic_number: int, *, version: str = "v6.8.0"
) -> LanthanideEEQParameters:
    z = int(atomic_number)
    if z != atomic_number or not 57 <= z <= 71:
        raise ValueError("lanthanide parameters require La--Lu (Z=57--71)")
    data, _ = _reference_payload()
    if version not in data["eeq_lanthanides"]:
        raise ValueError("supported lanthanide reference versions are v6.7.1 and v6.8.0")
    table = data["eeq_lanthanides"][version]
    return LanthanideEEQParameters(
        z, *(float(table[key][z - 57]) for key in ("chi", "gam", "cnf", "alp")),
        f"xTB-{version[1:]}-GFN-FF",
    )


@dataclass(frozen=True)
class FrozenLanthanideBondReference:
    atomic_numbers: tuple[int, int]
    intrinsic_coordination: tuple[float, float]
    r0_angstrom: float
    halide_pair_scale: float
    source_commit: str
    source_data_sha256: str
    version: str = LANTHANIDE_PRIOR_VERSION
    uncertainty_class: str = "SOURCE_PRIOR_REQUIRES_QM_REFINEMENT"

    def to_dict(self) -> dict[str, object]:
        return {
            **asdict(self),
            "source_license": "LGPL-3.0-or-later",
            "coordination_policy": "FROZEN_INTRINSIC_SYNTHON_COVALENT_COORDINATION",
            "charge_policy": "PRESERVE_ZAFF_CM5",
            "topology_policy": "PRESERVE_DECLARED_BONDS_NO_EEQ_LNH_FILTER",
            "radial_policy": "ZAFF_INVERSE_POWER_STRETCH",
            "strength_policy": "ZAFF_PERIODIC_PRIOR_NOT_GFNFF_BOND_ENERGY",
            "electronic_qualification": "NOT_QUALIFIED",
        }


def frozen_lanthanide_bond_reference(
    atomic_number_left: int,
    atomic_number_right: int,
    coordination_left: float,
    coordination_right: float,
) -> FrozenLanthanideBondReference:
    """Resolve the updated bond-length prior once, never during evaluation.

    The xTB fitted radius/CN formula and Ln-halide factors provide a length
    prior. The ZAFF compiler separately supplies its own depth and curvature
    and translates those to its permanent inverse-power radial form. This
    does not establish full GFN-FF parity or electronic accuracy for ZAFF.
    """
    numbers = (int(atomic_number_left), int(atomic_number_right))
    if numbers != (atomic_number_left, atomic_number_right) or not (
        all(1 <= z <= 86 for z in numbers) and any(57 <= z <= 71 for z in numbers)
    ):
        raise ValueError("the La--Lu bonded prior requires a partner in Z=1--86")
    coordination = (float(coordination_left), float(coordination_right))
    if any(not isfinite(cn) or cn < 0.0 for cn in coordination):
        raise ValueError("intrinsic covalent coordination must be finite and nonnegative")
    data, digest = _reference_payload()
    table = data["bond_reference"]
    periods = tuple(next(i for i, end in enumerate((2, 10, 18, 36, 54, 86)) if z <= end)
                    for z in numbers)
    radii = [table["r0_bohr"][z - 1] + table["cn_coefficient_bohr"][z - 1] * cn
             for z, cn in zip(numbers, coordination)]
    difference = abs(table["electronegativity_descriptor"][numbers[0] - 1]
                     - table["electronegativity_descriptor"][numbers[1] - 1])
    k1 = 0.005 * sum(table["en_polynomial_linear_by_period"][p] for p in periods)
    k2 = 0.005 * sum(table["en_polynomial_quadratic_by_period"][p] for p in periods)
    en_factor = 1.0 - k1 * difference - k2 * difference**2
    partner = numbers[1] if 57 <= numbers[0] <= 71 else numbers[0]
    halide_scale = float(table["halide_pair_scale"].get(str(partner), 1.0))
    distance = sum(radii) * en_factor * halide_scale * BOHR_TO_ANGSTROM
    if not isfinite(distance) or distance <= 0.0:
        raise ValueError("invalid frozen lanthanide bond reference")
    return FrozenLanthanideBondReference(
        numbers, coordination, distance, halide_scale, data["source_commit"], digest
    )


__all__ = [
    "LANTHANIDE_REFERENCE_SCHEMA", "LANTHANIDE_PRIOR_VERSION",
    "LanthanideEEQParameters", "FrozenLanthanideBondReference",
    "lanthanide_eeq_parameters", "frozen_lanthanide_bond_reference",
]


@lru_cache(maxsize=1)
def _qualified_radial_payload():
    payload=json.loads(files('matrix_zaff').joinpath('data/lanthanide_qualified_radial.json').read_text())
    if payload.get('schema')!='matrix.zaff.qualified_lanthanide_radial_library.v1':
        raise ValueError('unsupported qualified lanthanide radial library')
    return payload


def _canonical_hash(payload):
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def available_qualified_lanthanide_radial_cases() -> tuple[str,...]:
    """List artifact-specific CM5 qualifications, never elemental coverage."""
    return tuple(sorted(name for name,item in _qualified_radial_payload()['cases'].items()
        if item['qualification'].get('passed') is True))


class QualifiedLanthanideRadialModel:
    """One frozen LnX3 field restricted to its certified radial coordinate.

    This is not a generally qualified angular force field, an EEQ hybrid, a
    solvent model or an elemental parameter table. The full Cartesian Hessian
    is used internally only to contract the declared collective radial mode.
    """
    def __init__(self, record):
        from copy import deepcopy
        self._record=deepcopy(record)
        self._check()

    def _check(self):
        record=self._record;certificate=record['qualification']
        if certificate.get('schema')!='matrix.zaff.lanthanide_radial_qualification.v2' or certificate.get('curvature_reference_estimator')!='THREE_NODE_E_G_QUINTIC_HERMITE_SINGLE_STEP':
            raise ValueError('unsupported independent qualification protocol')
        if certificate.get('passed') is not True or not certificate.get('checks') or not all(v is True for v in certificate['checks'].values()):
            raise ValueError('failed or missing independent lanthanide qualification')
        if certificate.get('profile')!='ZAFF_CM5' or record['model'].get('charge_model')!='CM5':
            raise ValueError('this certificate applies only to intrinsic CM5 ZAFF')
        if _canonical_hash(record['model'])!=certificate['model_sha256'] or _canonical_hash(record['reference'])!=certificate['reference_sha256']:
            raise ValueError('stale lanthanide model or reference fingerprint')
        domain=record['model'].get('qualified_lanthanide_radial_domain',{})
        if domain.get('reference_sha256')!=certificate['reference_sha256'] or domain.get('radius_interval_angstrom')!=certificate['qualified_radius_interval_angstrom']:
            raise ValueError('qualified parameter domain does not match the certificate')
        low,high=certificate['qualified_radius_interval_angstrom']
        if not all(isfinite(float(r)) for r in (low,high)) or not 0<low<high:raise ValueError('invalid qualified radial interval')
        return certificate

    @property
    def model(self):
        from copy import deepcopy
        return deepcopy(self._record['model'])

    @property
    def qualification(self):
        from copy import deepcopy
        return deepcopy(self._record['qualification'])

    def evaluate(self, radius_angstrom):
        """Evaluate relative E, radial dE/dR and d²E/dR² in the finite domain."""
        import numpy as np
        from .seed_runtime import evaluate_zaff_seed_model
        certificate=self._check();r=float(radius_angstrom)
        low,high=certificate['qualified_radius_interval_angstrom']
        if isinstance(radius_angstrom,bool) or not isfinite(r) or not low<=r<=high:
            raise ValueError('radius is outside the independently qualified domain')
        reference=self._record['reference'];center=int(reference['center_index'])
        coordinates=np.asarray(reference['coordinates_angstrom'][center],float)
        direction=np.asarray(reference['direction_dxyz_bohr_dR_bohr'],float)
        xyz=coordinates+(r-certificate['reference_radius_angstrom'])*direction
        model=self._record['model'];result=evaluate_zaff_seed_model(model,xyz,hessian=True)
        origin=evaluate_zaff_seed_model(model,coordinates)
        return {'energy_relative_to_reference_hartree':float(result.energy_hartree-origin.energy_hartree),
            'radial_gradient_hartree_per_bohr':float(direction.ravel()@result.gradient_hartree_per_bohr),
            'radial_curvature_hartree_per_bohr2':float(direction.ravel()@result.hessian_hartree_per_bohr2@direction.ravel()),
            'model_sha256':certificate['model_sha256'],'radius_angstrom':r}


def load_qualified_lanthanide_radial_model(case: str) -> QualifiedLanthanideRadialModel:
    """Load a bound La/Gd/Lu fluoride/chloride field and its independent gates."""
    if case not in _qualified_radial_payload()['cases']:
        raise ValueError('unknown independently qualified lanthanide radial case')
    return QualifiedLanthanideRadialModel(_qualified_radial_payload()['cases'][case])
