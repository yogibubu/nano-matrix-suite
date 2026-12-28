"""Element/context GFN-FF bonded priors for intrinsic CM5 ZAFF.

Source: xTB 6.8.0, Grimme et al., LGPL-3.0-or-later (see versioned JSON).
This is a transfer, not a GFN-FF energy implementation or QM qualification.
ZAFF keeps Gaussian charge penetration at ALL pairs, including 1-2 and 1-3.
CM5 is never substituted into the source topological-EEQ force corrections.
Those corrections default to neutral; an explicit source-EEQ mode is available.
Source Hückel, ring, eta and metallic-character corrections are not inferred
from coordinates: established ZAFF synthon/library terms retain precedence.
"""
from functools import lru_cache
from importlib.resources import files
import hashlib
import json
import math

BOHR = 0.529177210903
VERSION = 'ZAFF_GFNFF_680_BONDED_CM5_TRANSFER.v1'


@lru_cache(maxsize=1)
def _payload():
    raw = files('matrix_zaff').joinpath('data/gfnff_bonded_xtb680.json').read_bytes()
    data = json.loads(raw)
    if data['schema'] != 'matrix.zaff.gfnff_bonded_source.v1':
        raise ValueError('unsupported GFN-FF bonded parameter schema')
    return data, hashlib.sha256(raw).hexdigest()


def _element(z):
    if isinstance(z, bool) or int(z) != z or not 1 <= int(z) <= 103:
        raise ValueError('GFN-FF bonded transfer supports integer Z=1--103')
    return {name: values[int(z)-1] for name, values in _payload()[0]['tables'].items()}


def _finite(value, label, minimum=None):
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ValueError(f'invalid {label}')
    return result


def _row(z):
    return next(i+1 for i, end in enumerate((2, 10, 18, 36, 54, 103)) if z <= end)


def _metal_type(p):
    return 0 if not p['metal'] else (4 if p['metal'] == 2 else
        int(p['group']) if p['group'] <= 2 else 3)


def _validate_charge_model(charge_model):
    if charge_model not in {'CM5', 'GFNFF_TOPOLOGICAL_EEQ'}:
        raise ValueError('bonded charge model must be CM5 or GFNFF_TOPOLOGICAL_EEQ')


def _metadata(charge_model):
    data, digest = _payload()
    return {'version': VERSION, 'source_commit': data['source_commit'],
        'source_data_sha256': digest, 'charge_model': charge_model,
        'bonded_polarity_correction': ('NEUTRAL_WITH_CM5' if charge_model == 'CM5' else 'UPSTREAM_TOPOLOGICAL_EEQ'),
        'qualification': 'SOURCE_TRANSFER_NOT_QM_QUALIFIED',
        'context_mapping': 'FROZEN_ZAFF_CN_BO_NO_HUCKEL_RING_ETA',
        'electrostatics_12_13': 'RETAINED_GAUSSIAN'}


def bonded_bond_parameters(zi, zj, cn_i, cn_j, *, bond_order=1., charge_i=0., charge_j=0., charge_model='CM5'):
    """Resolve general source strength/length at frozen ZAFF CN, BO and CM5.

    Source Gaussian depth and K2 are preserved by the compiler's positive
    inverse-power stretch. K3/K4 follow ZAFF, not the source Gaussian.
    Integer topological CN replaces source D3 CN; BO continuously interpolates
    source single/double/triple strengths. No molecule-specific fitted values.
    """
    _validate_charge_model(charge_model)
    a, b = _element(zi), _element(zj)
    zi, zj = int(zi), int(zj)
    ci, cj = (_finite(v, 'coordination', 0.) for v in (cn_i, cn_j))
    bo = _finite(bond_order, 'bond order', 0.)
    qi, qj = (_finite(v, 'frozen charge') for v in (charge_i, charge_j))
    ti, tj = _metal_type(a), _metal_type(b)
    metal = bool(ti or tj)
    strength = 3.40 if ti == tj == 4 else 1. if metal else (
        1.+.24*min(max(bo-1., 0.), 1.)+.74*min(max(bo-2., 0.), 1.))
    x = 15.*qi*qj*(25. if metal else 70.)
    logistic = math.exp(-max(x, 0.))/(1.+math.exp(-abs(x)))
    qfactors = (1., -.2, -.2, .70, .50)
    fqq = 1.+logistic*(.5*(qfactors[ti]+qfactors[tj]) if metal else .047)
    if charge_model == "CM5": fqq = 1.
    fcn = 1.
    for t, cn in ((ti, ci), (tj, cj)):
        if t:
            fcn /= 1.+({1:.100, 2:.100, 3:.030, 4:.036}[t])*cn**2
        elif not metal and zi > 10 and zj > 10:
            fcn /= 1.+.007*cn**2
    heavy, xh = 1., 1.
    for p, ligand, zl, zm in ((a,b,zj,zi),(b,a,zi,zj)):
        if p['metal'] == 2:
            if zl > 10: heavy = .65
            if zl == 15: heavy = 1.60
            if ligand['group'] == 6: heavy = .85
            if ligand['group'] == 7: heavy = 1.30
            if zl == 1: xh = .80 if _row(zm) <= 5 else 1.
        elif p['metal'] == 1 and zl == 1: xh = 1.20
    if not metal:
        for z, other in ((zi,zj),(zj,zi)):
            if z == 1: xh = {5:1.10,7:1.06,8:.93}.get(other,1.)
    depth = a['bond_angewChem2020']*b['bond_angewChem2020']*strength*fqq*heavy*xh*fcn
    en_scale = -.22 if 4 in (ti,tj) else .28 if metal else 1.
    exponent_bohr = .3731*(1.+.3171*en_scale*(a['en']-b['en'])**2+.2538*strength)
    shift = -.110
    if metal:
        for t in (ti,tj): shift += {0:0.,1:.2,2:.2,3:.05,4:.15}[t]
    elif zi == 1 or zj == 1: shift -= .050
    if zi > 10 and zj > 10:
        shift -= .11
        shift -= .11*((zi>18)+(zj>18))+.06*((zi>36)+(zj>36))
    linear = (29.84522887,-1.70549806,6.54013762,6.39169003,6.,5.6)
    quadratic = (-8.87843763,2.10878369,.08009374,-.85808076,-1.15,-1.3)
    ri,rj = _row(zi)-1,_row(zj)-1
    delta = abs(a['rab_en']-b['rab_en'])
    en_factor = 1.-.005*(linear[ri]+linear[rj])*delta-.005*(quadratic[ri]+quadratic[rj])*delta**2
    scale = 1.
    for z,other in ((zi,zj),(zj,zi)):
        if 57 <= z <= 71 or 89 <= z <= 103:
            scale = {9:.93533568,17:1.0190114,35:1.0425532,53:1.0551948}.get(other,scale)
    r0 = ((a['rab_r0']+a['rab_cnfak']*ci)+(b['rab_r0']+b['rab_cnfak']*cj)+shift)*en_factor*scale*BOHR
    curvature = 2.*depth*exponent_bohr/BOHR**2
    if min(depth, exponent_bohr, r0) <= 0. or not all(math.isfinite(v) for v in (depth,curvature,r0)):
        raise ValueError('nonphysical transferred bond parameters')
    return {'d_e_hartree':depth, 'r0_angstrom':r0,
        'alpha_per_angstrom':math.sqrt(curvature/(2.*depth)),
        'initial_curvature_hartree_per_angstrom2':curvature,
        'gfnff_gaussian_exponent_per_bohr2':exponent_bohr,
        'transfer':_metadata(charge_model)}


def bonded_angle_parameters(z_left, z_center, z_right, coordination, *,
        theta0_radian, observed_angle_radian, charges=(0.,0.,0.), charge_model='CM5'):
    """Transfer center/ligand angular factors and CN/polarity corrections.

    Local angular K2 is converted to the ZAFF damped cosine/sine family.
    For metals, source 90-degree/linear geometry rule is frozen at compile time;
    low coordination uses linear/trigonal/tetrahedral synthon geometry.
    """
    _validate_charge_model(charge_model)
    left,center,right = map(_element,(z_left,z_center,z_right))
    cn = _finite(coordination,'angular coordination',2.)
    theta = _finite(theta0_radian,'reference angle',0.)
    phi = _finite(observed_angle_radian,'observed angle',0.)
    if max(theta,phi) > math.pi: raise ValueError('angle outside [0,pi]')
    if len(charges) != 3: raise ValueError('angle requires three CM5 charges')
    ql,qc,qr = (_finite(v,'frozen charge') for v in charges)
    metal = any(p['metal'] for p in (left,center,right))
    f2 = 1.
    if center['metal']:
        theta = math.pi if cn==2 else 2.*math.pi/3. if cn==3 else math.acos(-1./3.) if cn==4 else math.pi/2.
        f2 = 1.35 if cn > 4 else 1.
        if phi > math.radians(160.): theta = math.pi
    fqq = 1.-qc*(ql+qr)*(-.54)*(2.5 if metal else 1.)
    if charge_model == "CM5": fqq = 1.
    if fqq < 0.: raise ValueError('source EEQ polarity yields negative transferred angular stiffness')
    amplitude = center['angl_angewChem2020']*left['angl2_angewChem2020']*right['angl2_angewChem2020']
    amplitude *= fqq*f2*(1.-2.36/cn**2)*(1.-.50*math.exp(-.64*(theta-math.pi)**2))
    # Runtime uses force_constant=2*k; nonlinear amplitude=k/sin(theta0)^2.
    k = amplitude if abs(math.sin(theta)) <= 1.e-5 else amplitude*math.sin(theta)**2
    return {'k_hartree_per_radian2':k, 'theta0_radian':theta,
        'gfnff_angular_amplitude_hartree':amplitude,'transfer':_metadata(charge_model)}
