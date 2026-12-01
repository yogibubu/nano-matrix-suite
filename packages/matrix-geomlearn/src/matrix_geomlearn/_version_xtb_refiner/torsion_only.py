"""Direct internal-coordinate training, without Jacobians or XYZ reconstruction.

The architecture is shared read-only with the RMSD experiment; preparation,
loss, evaluation and experiment artifacts are independent.
"""
import math
import torch
from torch.nn import functional as F
from .data import tensorize
from .losses import internal_coordinate_loss, internal_coordinate_targets, pair_distances, angle_values
from .torsion_rmsd import TorsionRefiner as TorsionRefiner, paths5, torsion_axes, dihedrals, wrap


def prepare_sample(record):
    s = tensorize(record, torch.device('cpu'))
    bonds = [tuple(b['atoms']) for b in record['bonds']]
    s['quintets'] = torch.tensor(paths5(len(record['symbols']), bonds), dtype=torch.long).reshape(-1, 5)
    torsions, kinds = torsion_axes(s['source'].double(), bonds, s['quartets'].tolist())
    s['torsion_quartets'] = torch.tensor(torsions, dtype=torch.long).reshape(-1, 4)
    s['torsion_kinds'] = kinds
    s['source_torsion'], s['source_torsion_mask'] = dihedrals(s['source'], s['torsion_quartets'])
    s['target_torsion'], s['target_torsion_mask'] = dihedrals(s['target'], s['torsion_quartets'])
    s['torsion_loss_mask'] = s['source_torsion_mask'] & s['target_torsion_mask']
    lookup = {tuple(q): i for i, q in enumerate(torsions)}
    canonical = lambda q: min(tuple(q), tuple(q[::-1]))
    s['quintet_torsions'] = torch.tensor([
        [lookup[canonical(q[:4])], lookup[canonical(q[1:])]]
        for q in s['quintets'].tolist()], dtype=torch.long).reshape(-1, 2)
    s.update(name=record['name'], split=record['split'], symbols=record['symbols'])
    return s


def objective(model, s, rmsd_weight=0., steps=None):
    if rmsd_weight != 0.:
        raise ValueError('This pipeline does not support RMSD loss')
    output = model(s)
    internal, _ = internal_coordinate_loss(output, s, bond_scale=.001,
        angle_scale_degrees=.1, angle_weight=2., regularization_bond_scale=.01,
        regularization_angle_scale_degrees=.5)
    error = wrap(output['torsion_correction'] - wrap(s['target_torsion'] - s['source_torsion']))[s['torsion_loss_mask']]
    torsion = F.smooth_l1_loss(error / math.radians(1.), torch.zeros_like(error), beta=1.) if error.numel() else internal * 0
    return internal + .5 * torsion, output, None


@torch.no_grad()
def assess(models, samples, steps=None, details=False):
    for model in models:
        model.eval()
    errors, source_errors, counts = [0., 0., 0.], [0., 0., 0.], [0, 0, 0]
    systems = []
    for s in samples:
        outputs = [m(s) for m in models]
        output = {k: torch.stack([o[k] for o in outputs]).mean(0)
                  for k in ('bond_correction', 'angle_correction')}
        phases = torch.stack([s['source_torsion'] + o['torsion_correction'] for o in outputs])
        phase = torch.atan2(torch.sin(phases).mean(0), torch.cos(phases).mean(0))
        output['torsion_correction'] = wrap(phase - s['source_torsion'])
        mask = s['torsion_loss_mask']
        bt, at = internal_coordinate_targets(s)
        targets = (bt, at, wrap(s['target_torsion'] - s['source_torsion'])[mask])
        predicted = (output['bond_correction'], output['angle_correction'], output['torsion_correction'][mask])
        absolute = []
        for i, (p, t) in enumerate(zip(predicted, targets)):
            err = (wrap(p-t) if i == 2 else p-t).abs()
            errors[i] += float(err.sum())
            source_errors[i] += float(t.abs().sum())
            counts[i] += err.numel()
            absolute.append(float(err.mean()) * (1 if i == 0 else 180/math.pi) if err.numel() else None)
        if details:
            source = (pair_distances(s['source'], s['bonds']), angle_values(s['source'], s['angles']), s['source_torsion'][mask])
            reference = (pair_distances(s['target'], s['bonds']), angle_values(s['target'], s['angles']), s['target_torsion'][mask])
            ids = (s['bonds'].tolist(), s['angles'].tolist(), s['torsion_quartets'][mask].tolist())
            primitives = {}
            for i, kind in enumerate(('bond', 'angle', 'torsion')):
                final = source[i] + predicted[i]
                if i == 2:
                    final = wrap(final)
                factor = 1 if i == 0 else 180/math.pi
                primitives[kind] = [dict(atoms_1based=[a+1 for a in atoms], source=float(a)*factor,
                    predicted=float(b)*factor, reference=float(c)*factor)
                    for atoms, a, b, c in zip(ids[i], source[i], final, reference[i])]
            systems.append(dict(name=s['name'], split=s['split'], bond_mae_angstrom=absolute[0],
                angle_mae_degrees=absolute[1], torsion_mae_degrees=absolute[2], primitives=primitives,
                undefined_source_torsions=int((~s['source_torsion_mask']).sum()),
                undefined_target_torsions=int((~s['target_torsion_mask']).sum())))
    result = dict(bond_mae_angstrom=errors[0]/max(counts[0], 1),
        angle_mae_degrees=errors[1]/max(counts[1], 1)*180/math.pi,
        torsion_mae_degrees=errors[2]/max(counts[2], 1)*180/math.pi,
        source_bond_mae_angstrom=source_errors[0]/max(counts[0], 1),
        source_angle_mae_degrees=source_errors[1]/max(counts[1], 1)*180/math.pi,
        source_torsion_mae_degrees=source_errors[2]/max(counts[2], 1)*180/math.pi,
        primitive_counts=counts)
    result['selection_score'] = result['bond_mae_angstrom']/.001 + result['angle_mae_degrees']/.1 + .5*result['torsion_mae_degrees']
    return (result, systems) if details else result
