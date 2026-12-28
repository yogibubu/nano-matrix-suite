"""Single-element Gupta second-moment potentials for small metallic clusters.

Parameters use eV and angstrom. The directed repulsive sum has no factor 1/2.
The Gupta part has no cutoff or periodic images. An optional short-range
three-body correction is serialized with the cluster and evaluated separately.
"""
from dataclasses import asdict, dataclass
import numpy as np
from .gupta_angular import (
    AG20_ANGULAR_THREE_BODY, AG20_38_ANGULAR_THREE_BODY, GUPTA_THREE_BODY_SCHEMA, GuptaThreeBodyParameters,
    gupta_three_body_energy_gradient, gupta_three_body_hessian_vector_product,
)

EV_TO_HARTREE = 1.0 / 27.211386245988
BOHR_TO_ANGSTROM = 0.52917721092
GUPTA_SCHEMA = "matrix.zaff.gupta_cluster.v1"


@dataclass(frozen=True)
class GuptaParameters:
    A: float
    xi: float
    p: float
    q: float
    r0: float

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in asdict(self).values()):
            raise ValueError("Gupta parameters must be finite and positive")
        if self.p <= self.q:
            raise ValueError("Gupta repulsion p must exceed q")

    def to_dict(self):
        return asdict(self)


# Cleri and Rosato, PRB 48, 22 (1993); fitted length is a separate choice.
CLERI_ROSATO_AG = GuptaParameters(.1028, 1.178, 10.928, 3.139, 2.89)
# Au values used for finite gold clusters by Rogan et al., JPCM 21,
# 084209 (2009), Table 1, attributed there to Cleri and Rosato.
CLERI_ROSATO_AU = GuptaParameters(.2061, 1.790, 10.229, 4.036, 2.88)
AG_CLUSTER_LENGTH_RESCALED = GuptaParameters(.1028, 1.178, 10.928, 3.139, 2.9384)
# This rescaled Ag fit is a paired Gupta + angular profile, not a replacement
# for legacy pure-Gupta payloads. Its angular companion is mandatory.
AG20_ANGULAR_GUPTA = GuptaParameters(.0611, .700, 10.93, 3.14, 2.940)
AG20_ANGULAR_PROFILE = 'AG20_GUPTA_ANGULAR_20261228'
AG20_38_ANGULAR_GUPTA = GuptaParameters(**{'A': 0.08525343989471508, 'xi': 1.0449278995481293, 'p': 9.79872528041278, 'q': 2.4627733596017776, 'r0': 2.9384})
AG20_38_ANGULAR_PROFILE = 'AG20_38_GUPTA_ANGULAR_QCD_20261228'
# Matched Au fit to the 32 Au20 and 28 Au38 QCD reference isomers.
AU20_38_ANGULAR_GUPTA = GuptaParameters(**{'A': 0.14390107777467076, 'xi': 0.9683800572238231, 'p': 8.901807237301579, 'q': 3.813281585399273, 'r0': 2.88})
AU20_38_ANGULAR_THREE_BODY = GuptaThreeBodyParameters(**{'weights_eV': [0.08533943111704198, -0.08164940838362625, -0.15443339153825586, 0.048160908095451635], 'penalty_eV': 0.0, 'r_on_ratio': 0.8800000790076747, 'r_off_ratio': 1.3868454150259129, 'legendre_correction_eV': [-0.04559976131315946, -0.012220703186801673, -0.008314876069643063, -0.004583438564430252, 0.00612193848925328], 'coordination_correction_eV': [0.1008739107816655, 0.03153628780766416, 0.5212972694322398, -0.1264231477945277, 0.013804262263375321]})
AU20_38_ANGULAR_PROFILE = 'AU20_38_GUPTA_ANGULAR_20261228'



def _arrays(coordinates, parameters):
    x = np.asarray(coordinates, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Gupta coordinates must be finite with shape (n, 3)")
    d = x[:, None] - x[None, :]
    r = np.linalg.norm(d, axis=-1)
    mask = ~np.eye(len(x), dtype=bool)
    if np.any(r[mask] <= 1e-10):
        raise ValueError("Gupta atoms must not coincide")
    r = np.where(mask, r, np.inf)
    rep = parameters.A * np.exp(-parameters.p * (r / parameters.r0 - 1))
    hop = np.exp(-2 * parameters.q * (r / parameters.r0 - 1))
    band = np.sqrt(hop.sum(axis=1))
    inv = np.divide(1., band, out=np.zeros_like(band), where=band > 1e-140)
    unit = np.divide(d, r[:, :, None], out=np.zeros_like(d), where=mask[:, :, None])
    radial = (-2 * parameters.p * rep + parameters.xi * parameters.q
              * hop * (inv[:, None] + inv[None, :])) / parameters.r0
    return x, r, rep, hop, band, inv, unit, radial


def gupta_energy_gradient(coordinates_angstrom, parameters=CLERI_ROSATO_AG):
    """Return eV and an (n,3) gradient in eV/angstrom; isolated atoms give zero."""
    _, _, rep, _, band, _, unit, radial = _arrays(coordinates_angstrom, parameters)
    return float(rep.sum() - parameters.xi * band.sum()), (radial[:, :, None] * unit).sum(1)


def gupta_hessian_vector_product(coordinates_angstrom, vector_angstrom,
                                 parameters=CLERI_ROSATO_AG):
    """Analytic derivative of the gradient along a Cartesian displacement."""
    x, r, rep, hop, _, inv, unit, radial = _arrays(coordinates_angstrom, parameters)
    v = np.asarray(vector_angstrom, dtype=float)
    if v.shape != x.shape or not np.isfinite(v).all():
        raise ValueError("Gupta vector must be finite and match coordinates")
    dv = v[:, None] - v[None, :]
    dr = (unit * dv).sum(-1)
    dhop = -2 * parameters.q / parameters.r0 * hop * dr
    dband = .5 * inv * dhop.sum(1)
    dinv = -dband * inv**2
    derivative = (2 * (parameters.p / parameters.r0)**2 * rep * dr
                  + parameters.xi * parameters.q / parameters.r0
                  * (dhop * (inv[:, None] + inv[None, :])
                     + hop * (dinv[:, None] + dinv[None, :])))
    transverse = (dv - unit * dr[:, :, None]) / r[:, :, None]
    return (derivative[:, :, None] * unit + radial[:, :, None] * transverse).sum(1)


def validate_gupta_clusters(model):
    """Validate the explicit small-cluster partition; keep host electrostatics."""
    records = model.get("metallic_clusters", ())
    used = set()
    for record in records:
        if record.get("schema") != GUPTA_SCHEMA:
            raise ValueError("unsupported Gupta cluster schema")
        parameters = GuptaParameters(**record["parameters_eV_angstrom"])
        angular_record = record.get("three_body")
        angular = None
        if record.get('three_body_required', False) and angular_record is None:
            raise ValueError("The Gupta field requires its serialized three-body term")
        if angular_record is not None:
            if (not isinstance(angular_record, dict)
                    or angular_record.get("schema") != GUPTA_THREE_BODY_SCHEMA):
                raise ValueError("unsupported Gupta three-body schema")
            try:
                angular = GuptaThreeBodyParameters(**angular_record["parameters"])
            except (KeyError, TypeError) as error:
                raise ValueError("invalid Gupta three-body parameters") from error
            if angular_record.get('parameter_status', 'PROVISIONAL') not in ('FITTED', 'PROVISIONAL'):
                raise ValueError("invalid three-body parameter status")
        if parameters == AG20_ANGULAR_GUPTA and record['element'] == 'Ag' and angular is None:
            raise ValueError("The Ag20 fitted Gupta coefficients require their three-body term")
        if (angular_record is not None and angular_record.get('profile_id') == AG20_ANGULAR_PROFILE
                and (parameters != AG20_ANGULAR_GUPTA or record['element'] != 'Ag'
                     or angular != AG20_ANGULAR_THREE_BODY)):
            raise ValueError("The fitted Ag20 angular term requires its paired Ag Gupta coefficients")
        if parameters == AU20_38_ANGULAR_GUPTA and record['element'] == 'Au' and angular is None:
            raise ValueError("The Au fitted Gupta coefficients require their angular term")
        if (angular_record is not None and angular_record.get('profile_id') == AU20_38_ANGULAR_PROFILE
                and (parameters != AU20_38_ANGULAR_GUPTA or record['element'] != 'Au'
                     or angular != AU20_38_ANGULAR_THREE_BODY)):
            raise ValueError("The fitted Au angular term requires its paired Au Gupta coefficients")
        if parameters == AG20_38_ANGULAR_GUPTA and record['element'] == 'Ag' and angular is None:
            raise ValueError("The Ag20/38 Gupta coefficients require their angular term")
        if (angular_record is not None and angular_record.get('profile_id') == AG20_38_ANGULAR_PROFILE
                and (parameters != AG20_38_ANGULAR_GUPTA or record['element'] != 'Ag'
                     or angular != AG20_38_ANGULAR_THREE_BODY)):
            raise ValueError("The Ag20/38 angular term requires its paired Ag Gupta coefficients")
        indices = record["atoms"]
        if not indices or any(type(i) is not int or i < 0 or i >= len(model["atoms"])
                              for i in indices) or len(set(indices)) != len(indices):
            raise ValueError("invalid Gupta atom indices")
        if used.intersection(indices):
            raise ValueError("Gupta clusters must not overlap")
        used.update(indices)
        if any(model["atoms"][i] != record["element"] for i in indices):
            raise ValueError("Gupta cluster must contain one declared element")
        for family in ("bonds", "angles", "torsions", "out_of_plane", "linear_bends",
                       "torsion_pairs", "ring_angle_corrections"):
            if any(set(term.get("atoms", ())).intersection(indices)
                   for term in model.get(family, ())):
                raise ValueError("Gupta atoms must not also have molecular bonded terms")
        if record.get("internal_vdw") != "REPLACE_WITH_GUPTA":
            raise ValueError("Gupta must replace internal host vdW terms")
    return records


def gupta_filter_vdw_pairs(model, pairs):
    records = model.get("metallic_clusters", ())
    if not records:
        return pairs
    memberships = {i: k for k, rec in enumerate(records) for i in rec["atoms"]}
    filtered = [(int(i), int(j)) for i, j in pairs
                if i not in memberships or j not in memberships
                or memberships[i] != memberships[j]]
    return np.asarray(filtered, dtype=np.intp).reshape(-1, 2)


def gupta_seed_contribution(model, coordinates, vector_bohr=None):
    xyz = np.asarray(coordinates, dtype=float)
    energy, derivative = 0., np.zeros_like(xyz)
    for record in validate_gupta_clusters(model):
        idx = record["atoms"]
        parameters = GuptaParameters(**record["parameters_eV_angstrom"])
        angular_record = record.get("three_body")
        angular = (None if angular_record is None else
                   GuptaThreeBodyParameters(**angular_record["parameters"]))
        if vector_bohr is None:
            e, g = gupta_energy_gradient(xyz[idx], parameters)
            if angular is not None:
                e3, g3 = gupta_three_body_energy_gradient(xyz[idx], parameters.r0, angular)
                e += e3
                g += g3
            energy += e * EV_TO_HARTREE
            derivative[idx] += g * EV_TO_HARTREE * BOHR_TO_ANGSTROM
        else:
            v = np.asarray(vector_bohr).reshape(xyz.shape)[idx]
            hv = gupta_hessian_vector_product(xyz[idx], v, parameters)
            if angular is not None:
                hv += gupta_three_body_hessian_vector_product(xyz[idx], v, parameters.r0, angular)
            derivative[idx] += hv * (EV_TO_HARTREE * BOHR_TO_ANGSTROM**2)
    return energy, derivative.ravel()
