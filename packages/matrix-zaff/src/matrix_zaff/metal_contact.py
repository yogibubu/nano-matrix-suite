"""Differentiable static Cappelli response and residual metal/ligand contacts.

The host supplies molecular terms, cross Exp-PE and Gupta cohesion. This module
adds only neutral-metal static charge/dipole induction and the fitted residual.
Coordinates enter in angstrom; runtime derivatives are converted to atomic units.
"""
import numpy as np

SCHEMA = 'matrix.zaff.metal_ligand_contact.v1'
BOHR = .529177210903
KCAL_PER_HARTREE = 627.5094740631


def validate_metal_contacts(model):
    records = model.get('metal_ligand_contacts', ())
    if not records:
        return records
    if model.get('charge_response', {}).get('default_model') != 'frozen_gaussian':
        raise ValueError('Cappelli metal contacts require the fitted frozen Gaussian host')
    used_metal = set()
    for r in records:
        if r.get('schema') != SCHEMA:
            raise ValueError('unsupported metal contact schema')
        ligand, metal = r['ligand_atoms'], r['metal_atoms']
        if (not ligand or not metal or set(ligand) & set(metal)
                or len(set(ligand + metal)) != len(ligand + metal)
                or any(type(i) is not int or i < 0 or i >= len(model['atoms']) for i in ligand + metal)):
            raise ValueError('invalid metal/ligand partition')
        if used_metal & set(metal):
            raise ValueError('one coupled response record is required per metal cluster')
        used_metal.update(metal)
        if not any(set(g['atoms']) == set(metal) for g in model.get('metallic_clusters', ())):
            raise ValueError('metal contact requires the matching Gupta partition')
        if any(model['atoms'][i] != r['element'] for i in metal):
            raise ValueError('metal contact element mismatch')
        if len(r['ligand_charges_e']) != len(ligand) or abs(sum(r['ligand_charges_e'])) > 1e-8:
            raise ValueError('the fitted ligand charge vector must be complete and neutral')
        for i, charge in zip(ligand, r['ligand_charges_e']):
            if abs(model['nonbonded_atoms'][i]['atomic_charge'] - charge) > 1e-10:
                raise ValueError('host and contact ligand charges differ')
        if any(abs(model['nonbonded_atoms'][i]['atomic_charge']) > 1e-12 for i in metal):
            raise ValueError('Cappelli reference metal charges must be zero')
        if (len(r['ring_indices']) != 6 or len(set(r['ring_indices'])) != 6
                or len(r['lone_pair_indices']) != 3
                or any(type(i) is not int or i < 0 or i >= len(ligand)
                       for i in r['ring_indices'] + r['lone_pair_indices'])):
            raise ValueError('invalid fitted pyridine atom indices')
        if any(not np.isfinite(r['cappelli'][key]) or r['cappelli'][key] <= 0
               for key in ('alpha0_bohr3','hardness_hartree','charge_width_bohr','dipole_width_bohr')):
            raise ValueError('static Cappelli parameters must be finite and positive')
        p = r['parameters']
        if 'pi_damping_A' in p:
            functional = r.get('functional', {})
            if not functional.get('directional_morse_repulsion') or not functional.get('coordination_scaled_ring') or p['pi_damping_A'] <= 0:
                raise ValueError('directional v3 parameters require their complete angular functional')
        if any(not np.isfinite(v) for v in p.values()):
            raise ValueError('metal contact parameters must be finite')
        if min(p[k] for k in ('D3','D9','a','eps','sigma')) <= 0:
            raise ValueError('invalid positive metal contact parameters')
        if p['pi_C6'] < 0 or p['pi_CN_attenuation'] < 0 or p['pi_range_CN'] <= -1:
            raise ValueError('invalid damped ring parameters')
    return records


def _energy(record, xyz, return_static_matrix=False):
    import autograd.numpy as an
    from autograd.scipy.special import erf
    ligand, metal = record['ligand_atoms'], record['metal_atoms']
    mol, core = xyz[ligand], xyz[metal]
    p = record['parameters']; n = len(metal)
    delta = core[:,None] - core[None,:]
    eye = an.eye(n)
    distance = an.sqrt(an.sum(delta*delta, axis=-1) + eye)
    t = an.clip((distance - 3.2)/.6, 0., 1.)
    cn = an.sum((1-t**3*(10-15*t+6*t*t))*(1-eye), axis=1)
    ni, c1, c2 = record['lone_pair_indices']
    v1, v2 = mol[c1]-mol[ni], mol[c2]-mol[ni]
    u = -(v1/an.linalg.norm(v1) + v2/an.linalg.norm(v2))
    u = u/an.linalg.norm(u)
    normal = an.cross(v1,v2); normal = normal/an.linalg.norm(normal)
    vec = core - mol[ni]
    radius = an.sqrt(an.sum(vec*vec, axis=1))
    angular = an.maximum(an.dot(vec,u)/radius, 0.)**4
    fraction = an.clip((cn-3.)/6., -.5, 1.)
    depth = p['D3'] + fraction*(p['D9']-p['D3'])
    re = p['Re3'] + fraction*(p['Re9']-p['Re3'])
    x = an.exp(-p['a']*(radius-re))
    directional = record.get('functional', {}).get('directional_morse_repulsion', False)
    residual = an.sum(angular*depth*(x*x-2*x) if directional else depth*(x*x-2*angular*x))
    ring = mol[record['ring_indices']]
    d = core[None] - ring[:,None]
    r = an.sqrt(an.sum(d*d, axis=-1))
    if record.get('functional', {}).get('coordination_scaled_ring', False):
        scale = 1+p['pi_range_CN']*cn/(cn+3.)
        y = p['sigma']*scale[None,:]/r
        weight = (an.dot(d,normal)/r)**4/(1+p['pi_CN_attenuation']*cn[None,:])
        residual += p['eps']*an.sum(weight*(2*y**9-3*y**6))
        damping = p['pi_damping_A']*scale
        residual -= p['pi_C6']*an.sum(weight/(r**6+damping[None,:]**6))
    else:
        y = p['sigma']/r
        residual += p['eps']*an.sum(2*y**9-3*y**6)
        pi_weight = (an.dot(d,normal)/r)**2
        damping = 3.*(1+p['pi_range_CN']*cn/(cn+3.))
        residual -= p['pi_C6']*an.sum(pi_weight/(r**6+damping[None,:]**6)/(1+p['pi_CN_attenuation']*cn[None,:]))
    # Static Gaussian multipole functional, in atomic units.
    a = record['cappelli']; core_b = core/BOHR; mol_b = mol/BOHR
    diff = core_b[:,None] - core_b[None,:]
    rcc = an.sqrt(an.sum(diff*diff, axis=-1)+eye)
    rq, rm = a['charge_width_bohr'], a['dipole_width_bohr']
    def potential(r,w):
        return erf(r/w)/r
    def slope_factor(r,w):
        return (2*an.exp(-(r/w)**2)/(an.sqrt(an.pi)*w)-potential(r,w))/r**2
    qq = potential(rcc,an.sqrt(2.)*rq)*(1-eye) + eye*a['hardness_hartree']
    w = an.sqrt(rq*rq+rm*rm)
    mixed = slope_factor(rcc,w)[:,:,None]*diff
    qm = -an.reshape(mixed,(n,3*n))
    w = an.sqrt(2.)*rm
    g = slope_factor(rcc,w)
    slope = 2*an.exp(-(rcc/w)**2)/(an.sqrt(an.pi)*w)
    b = -2*slope/w**2-3*g
    unit = diff/rcc[:,:,None]
    h = g[:,:,None,None]*an.eye(3) + b[:,:,None,None]*unit[:,:,:,None]*unit[:,:,None,:]
    h = h*(1-eye)[:,:,None,None]
    mm = -an.reshape(an.transpose(h,(0,2,1,3)),(3*n,3*n)) + an.eye(3*n)/a['alpha0_bohr3']
    matrix = an.concatenate([an.concatenate([qq,qm],axis=1),an.concatenate([qm.T,mm],axis=1)],axis=0)
    if return_static_matrix:
        return matrix
    constraint = an.concatenate([an.ones(n),an.zeros(3*n)])
    kkt = an.concatenate([an.concatenate([matrix,constraint[:,None]],axis=1),an.concatenate([constraint,an.zeros(1)])[None,:]],axis=0)
    d = core_b[:,None]-mol_b[None,:]
    radius = an.sqrt(an.sum(d*d,axis=-1))
    q = an.array(record['ligand_charges_e'])
    phi = an.dot(potential(radius,rq),q)
    grad_phi = an.sum(slope_factor(radius,rm)[:,:,None]*d*q[None,:,None],axis=1)
    source = an.concatenate([phi,an.reshape(grad_phi,(-1,)),an.zeros(1)])
    induced = -an.linalg.solve(kkt,source)
    induction = .5*an.dot(source,induced)
    return residual/KCAL_PER_HARTREE + induction


def metal_contact_contribution(model, coordinates, *, gradient=False, vector_bohr=None):
    records = validate_metal_contacts(model)
    xyz = np.asarray(coordinates,dtype=float)
    if not records:
        return 0., np.zeros(xyz.size)
    for record in records:
        try:
            np.linalg.cholesky(np.asarray(_energy(record,xyz,return_static_matrix=True)))
        except np.linalg.LinAlgError as error:
            raise ValueError('static metal response is not positive definite') from error
    import autograd.numpy as an
    from autograd import grad, make_hvp
    def fun(flat):
        points = an.reshape(flat,xyz.shape)
        return sum(_energy(record,points) for record in records)
    flat = xyz.ravel()
    if vector_bohr is not None:
        hvp, _ = make_hvp(fun)(flat)
        v = np.asarray(vector_bohr).reshape(-1)
        return 0., np.asarray(hvp(v))*BOHR**2
    energy = float(fun(flat))
    derivative = np.asarray(grad(fun)(flat))*BOHR if gradient else np.zeros(xyz.size)
    return energy, derivative
