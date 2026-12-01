"""Float64 source-only descriptors; sparse, molecule-local edge construction."""
import numpy as np
from .chemistry import (Atom, ELEMENTS, infer_bonds, valence_angles,
                        valence_quartets, atom_descriptors,
                        hydrogen_bond_candidates, pauling_bond_order)
from .core_valence import cv

Z_TO_SYMBOL = {v[0]: k for k, v in ELEMENTS.items()}
DESCRIPTORS = ('log_delocalization', 'coordination', 'rigidity',
               'weighted_degree', 'degree', 'hbond_donor_strength',
               'hbond_hydrogen_strength', 'hbond_acceptor_strength', 'hbond_count')
SCALES = np.array([4., 17., 1., 4., 4., 1., 1., 1., 3.])


def internal(x, bonds, angles):
    lengths = np.linalg.norm(x[bonds[:, 0]] - x[bonds[:, 1]], axis=1)
    u = x[angles[:, 0]] - x[angles[:, 1]]
    v = x[angles[:, 2]] - x[angles[:, 1]]
    theta = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u*v).sum(1))
    return lengths, theta


def plane_features(x, q):
    if not len(q):
        return np.empty((0, 3))
    d = [x[q[:, i+1]]-x[q[:, i]] for i in range(3)]
    d = [v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-30) for v in d]
    n1, n2 = np.cross(d[0], d[1]), np.cross(d[1], d[2])
    s1 = np.sqrt((n1*n1).sum(1)+1e-30)
    s2 = np.sqrt((n2*n2).sum(1)+1e-30)
    c = np.clip((n1*n2).sum(1)/(s1*s2), -1., 1.)
    t = np.clip((np.minimum(s1, s2)-.001)/.001, 0., 1.)
    rho = 3*t*t-2*t*t*t
    raw = np.stack((c, 2*c*c-1, 4*c**3-3*c), axis=1)
    return rho[:, None]*raw+(1-rho[:, None])*np.array([0., -1., 0.])


def source_features(z, coordinates):
    """Target coordinates are intentionally not an argument."""
    z = np.asarray(z, dtype=np.int64)
    x = np.asarray(coordinates, dtype=np.float64)
    if x.shape != (len(z), 3) or not np.isfinite(x).all():
        raise ValueError('Invalid source geometry')
    symbols = [Z_TO_SYMBOL[int(i)] for i in z]
    atoms = [Atom(s, tuple(v)) for s, v in zip(symbols, x)]
    bp = infer_bonds(atoms)
    b = np.asarray(bp, dtype=np.int64).reshape(-1, 2)
    a = np.asarray(valence_angles(len(z), bp), dtype=np.int64).reshape(-1, 3)
    q = np.asarray(valence_quartets(len(z), bp), dtype=np.int64).reshape(-1, 4)
    hb = hydrogen_bond_candidates(atoms, bp)
    desc = atom_descriptors(atoms, bp, hydrogen_bonds=hb)
    atom_x = np.column_stack((z/20., [at.mass/35.5 for at in atoms],
                              np.array([[r[k] for k in DESCRIPTORS] for r in desc])/SCALES))
    # Matrix indices are [receiver, sender], matching the reference model.
    displacement = x[None, :, :]-x[:, None, :]
    dist = np.linalg.norm(displacement, axis=-1)
    e = np.zeros((len(z), len(z), 17), dtype=np.float64)
    orders = np.zeros((len(z), len(z)))
    for i, j in bp:
        orders[i, j] = orders[j, i] = pauling_bond_order(atoms[i], atoms[j])
        e[i, j, :2] = e[j, i, :2] = (1., orders[i, j])
    # Direction code follows the manuscript: 1 at H receiver, 0 at A receiver.
    # The historic implementation used -1 at A; this discrepancy is documented.
    for row in hb:
        _, h, acceptor = row['atoms']
        values = [1., row['score'], row['angle_cosine'], 0.]
        e[h, acceptor, 2:6] = values
        e[acceptor, h, 2:6] = values
        e[h, acceptor, 5] = 1.
    bvalues, avalues = internal(x, b, a)
    for (i, j, k), theta in zip(a, avalues):
        value = np.array([1., np.cos(theta), orders[i, j]+orders[j, k],
                          abs(orders[i, j]-orders[j, k])])
        e[i, k, 7:11] += value
        e[k, i, 7:11] += value
    count = e[:, :, 7].copy()
    e[:, :, 6] = count > 0
    e[:, :, 8:11] /= np.maximum(count[:, :, None], 1.)
    e[:, :, 7] = np.minimum(count, 3.)/3.
    for (i, j, k, l), plane in zip(q, plane_features(x, q)):
        value = np.r_[1., plane, orders[i, j]+orders[j, k]+orders[k, l]]
        e[i, l, 12:17] += value
        e[l, i, 12:17] += value
    count = e[:, :, 12].copy()
    e[:, :, 11] = count > 0
    e[:, :, 13:17] /= np.maximum(count[:, :, None], 1.)
    e[:, :, 12] = np.minimum(count, 3.)/3.
    mask = (dist < 5.) | (e[:, :, 0] > 0) | (e[:, :, 2] > 0) | (e[:, :, 6] > 0) | (e[:, :, 11] > 0)
    np.fill_diagonal(mask, False)
    receivers, senders = np.where(mask)
    distances = dist[receivers, senders]
    if np.any(distances < 1e-10):
        raise ValueError('Coincident source atoms')
    radial = np.exp(-9.*(distances[:, None]-np.linspace(0., 5., 16))**2)
    radial *= np.where(distances < 5., .5*(1+np.cos(np.pi*distances/5.)), 0.)[:, None]
    bond_orders = orders[b[:, 0], b[:, 1]]
    bond_geom = np.column_stack((bvalues/5., bond_orders))
    lv = np.linalg.norm(x[a[:, 0]]-x[a[:, 1]], axis=1)
    rv = np.linalg.norm(x[a[:, 2]]-x[a[:, 1]], axis=1)
    lo, ro = orders[a[:, 0], a[:, 1]], orders[a[:, 1], a[:, 2]]
    angle_geom = np.column_stack((np.cos(avalues), (lv+rv)/5., abs(lv-rv)/5., lo+ro, abs(lo-ro)))
    return dict(x=atom_x.astype('float32'), bonds=b, angles=a,
                senders=senders, receivers=receivers,
                directions=(displacement[receivers, senders]/distances[:, None]).astype('float32'),
                radial=radial.astype('float32'), edge=e[receivers, senders].astype('float32'),
                bond_geom=bond_geom.astype('float32'), angle_geom=angle_geom.astype('float32'),
                source_bond=bvalues, source_angle=avalues)


def sample(z, x, target=None, name='', de_core=False, expected_bonds=None, expected_angles=None):
    f = source_features(z, x)
    if expected_bonds is not None and not np.array_equal(expected_bonds, f['bonds']):
        raise ValueError(f'Source bonds do not match audited release: {name}')
    if expected_angles is not None and not np.array_equal(expected_angles, f['angles']):
        raise ValueError(f'Source angles do not match audited release: {name}')
    symbols = [Z_TO_SYMBOL[int(i)] for i in z]
    f['cv'] = np.array([cv(symbols[i], symbols[j]) if de_core else 0. for i, j in f['bonds']])
    f['name'] = name
    if target is not None:
        y = np.asarray(target, dtype=np.float64)
        if y.shape != np.shape(x) or not np.isfinite(y).all():
            raise ValueError('Invalid target geometry')
        target_atoms = [Atom(s, tuple(v)) for s, v in zip(symbols, y)]
        if infer_bonds(target_atoms) != [tuple(v) for v in f['bonds']]:
            raise ValueError(f'Target/source connectivity mismatch: {name}')
        tb, ta = internal(y, f['bonds'], f['angles'])
        f['bond_target'] = tb-f['source_bond']-f['cv']
        f['angle_target'] = ta-f['source_angle']
    from .hbond import contacts, hbf_delta
    observed = contacts(symbols, np.asarray(x), f['bonds'])
    triplets = np.asarray([[c['donor'],c['hydrogen'],c['acceptor']] for c in observed], dtype=np.int64).reshape(-1,3)
    pairs = triplets[:,1:]
    source_d, source_a = internal(np.asarray(x), pairs, triplets)
    hb_offset = np.asarray([hbf_delta(float(r),float(t),symbols[int(a)]) if de_core else 0.
                            for r,t,(_,h,a) in zip(source_d,source_a,triplets)])
    f.update(hb_pairs=pairs, hb_triplets=triplets, source_hbd=source_d, source_hba=source_a,
             hbf_offset=hb_offset, hbd_geom=np.column_stack((source_d/5.,np.cos(source_a))).astype('float32'),
             hba_geom=np.column_stack((np.cos(source_a),source_d/5.,source_d*0,source_d*0,source_d*0)).astype('float32'))
    if target is not None:
        td, ta = internal(np.asarray(target), pairs, triplets)
        f['hbd_target']=td-source_d-hb_offset
        f['hba_target']=ta-source_a
    return f
