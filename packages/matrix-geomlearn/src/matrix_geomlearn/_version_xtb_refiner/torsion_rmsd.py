"""Internal-coordinate predictor and differentiable local Wilson reconstruction.

The source Jacobian is audited/cached and updated during reconstruction;
nonlinear residuals are iterated with a damped solve. Reconstruction is approximate, not a QC
optimization. Targets are never used to construct the source Jacobian/masks.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from .chemistry import neighbor_lists
from .data import tensorize
from .losses import angle_values, pair_distances, internal_coordinate_loss
from .model import GeometryRefiner


def paths5(n, bonds):
    neighbors = neighbor_lists(n, bonds)
    paths = set()
    def extend(path):
        if len(path) == 5:
            paths.add(min(tuple(path), tuple(path[::-1])))
            return
        for atom in neighbors[path[-1]]:
            if atom not in path:
                extend(path + [atom])
    for atom in range(n):
        extend([atom])
    return sorted(paths)


def torsion_axes(x,bonds,proper):
    """Add effective axes across nearly linear 2/3-bond segments.

    For A-B-C-D-E with B-C-D linear, A-B-D-E is well-defined while
    both consecutive four-atom dihedrals are undefined. This handles
    allenes/alkynes without assigning an arbitrary Cartesian bend direction.
    Selection uses source geometry only; original quartets remain unchanged.
    """
    neighbors=neighbor_lists(len(x),bonds)
    result={tuple(q):'proper' for q in proper}
    def extend(axis):
        if len(axis)>=3:
            for first in neighbors[axis[0]]:
                for last in neighbors[axis[-1]]:
                    if first not in axis and last not in axis and first!=last:
                        q=(first,axis[0],axis[-1],last)
                        q=min(q,q[::-1])
                        result.setdefault(q,'linear-axis')
        if len(axis)==4: return
        for atom in neighbors[axis[-1]]:
            if atom in axis: continue
            left=x[axis[-2]]-x[axis[-1]]
            right=x[atom]-x[axis[-1]]
            cosine=float((left*right).sum()/(left.norm()*right.norm()).clamp_min(1e-12))
            if cosine<-.999:
                extend(axis+[atom])
    for first,second in bonds:
        extend([first,second]); extend([second,first])
    keys=sorted(result)
    return keys,[result[q] for q in keys]


def dihedrals(x, quartets):
    if not quartets.numel():
        return x.new_empty(0), torch.empty(0, dtype=torch.bool, device=x.device)
    i, j, k, l = quartets.unbind(1)
    a, b, c = x[i]-x[j], x[k]-x[j], x[l]-x[k]
    axis = F.normalize(b, dim=-1, eps=1e-12)
    v = a - (a*axis).sum(-1, keepdim=True)*axis
    w = c - (c*axis).sum(-1, keepdim=True)*axis
    # Smooth norms keep second derivatives finite at undefined linear torsions.
    nv = torch.sqrt(v.square().sum(-1)+1e-20)
    nw = torch.sqrt(w.square().sum(-1)+1e-20)
    valid = (nv / a.norm(dim=-1).clamp_min(1e-12) > 1e-3) & (nw / c.norm(dim=-1).clamp_min(1e-12) > 1e-3)
    v, w = v/nv.clamp_min(1e-12)[:,None], w/nw.clamp_min(1e-12)[:,None]
    cosine = (v*w).sum(-1)
    sine = (torch.linalg.cross(axis, v, dim=-1)*w).sum(-1)
    # atan2(0,0) has undefined gradients: invalid rows get a safe constant.
    phi = torch.atan2(torch.where(valid, sine, torch.zeros_like(sine)),
                      torch.where(valid, cosine, torch.ones_like(cosine)))
    return phi, valid


def wrap(x):
    return torch.atan2(torch.sin(x), torch.cos(x))


def aligned_mse(x, target):
    """Kabsch value with envelope gradient, no SVD-vector differentiation.

At the optimum rotation, its derivative does not contribute to the first
derivative of the minimized squared residual. Degeneracies get a minimizer
subgradient. Reflections are explicitly forbidden.
"""
    a, b = x-x.mean(0), target-target.mean(0)
    with torch.no_grad():
        u, _, vh = torch.linalg.svd(a.detach().T @ b.detach())
        d = torch.eye(3, dtype=x.dtype, device=x.device)
        d[-1,-1] = torch.sign(torch.det(u@vh))
        rotation = u @ d @ vh
    return ((a@rotation-b).square().sum(-1)).mean()


def q_values(x, sample):
    distances = pair_distances(x, sample['bonds']) / .01
    angles = sample['angles']
    if angles.numel():
        a, b = x[angles[:,0]]-x[angles[:,1]], x[angles[:,2]]-x[angles[:,1]]
        cosines = (F.normalize(a,dim=-1,eps=1e-12)*F.normalize(b,dim=-1,eps=1e-12)).sum(-1)
    else:
        cosines = x.new_empty(0)
    phi, _ = dihedrals(x, sample['torsion_quartets'])
    phi = phi[sample['source_torsion_mask']]
    return torch.cat((distances, cosines/math.radians(.5),
                      torch.sin(phi)/math.radians(5.), torch.cos(phi)/math.radians(5.)))


def prepare_sample(record, damping=1e-3):
    sample = tensorize(record, torch.device('cpu'))
    bonds = [tuple(b['atoms']) for b in record['bonds']]
    sample['quintets'] = torch.tensor(paths5(len(record['symbols']), bonds),dtype=torch.long).reshape(-1,5)
    torsions,kinds=torsion_axes(sample['source'].double(),bonds,sample['quartets'].tolist())
    sample['torsion_quartets']=torch.tensor(torsions,dtype=torch.long).reshape(-1,4)
    sample['torsion_kinds']=kinds
    sample['source_torsion'], sample['source_torsion_mask'] = dihedrals(sample['source'],sample['torsion_quartets'])
    sample['target_torsion'], target_mask = dihedrals(sample['target'],sample['torsion_quartets'])
    sample['torsion_loss_mask'] = sample['source_torsion_mask'] & target_mask
    sample['target_torsion_mask'] = target_mask
    lookup = {tuple(q): i for i,q in enumerate(sample['torsion_quartets'].tolist())}
    canonical = lambda q: min(tuple(q),tuple(q[::-1]))
    sample['quintet_torsions'] = torch.tensor(
        [[lookup[canonical(q[:4])],lookup[canonical(q[1:])]] for q in sample['quintets'].tolist()],
        dtype=torch.long).reshape(-1,2)
    x = sample['source'].double()
    with torch.enable_grad():
        jac = torch.autograd.functional.jacobian(lambda y:q_values(y,sample),x,vectorize=True).reshape(-1,x.numel())
    if not torch.isfinite(jac).all():
        raise ValueError(f"Nonfinite source Wilson Jacobian: {record['name']}")
    # Positive damping removes translational/rotational and redundant null modes.
    gram = jac.T @ jac + damping * torch.eye(x.numel(),dtype=torch.float64)
    sample['reconstruction_map'] = torch.linalg.solve(gram,jac.T).detach()
    sample['q_source'] = q_values(x,sample).detach()
    sample['name'] = record['name']
    sample['split'] = record['split']
    return sample


def reconstruct(sample, output, steps=12):
    source = sample['source'].double()
    source_lengths = pair_distances(source,sample['bonds'])
    source_angles = angle_values(source,sample['angles'])
    source_phi = dihedrals(source,sample['torsion_quartets'])[0]
    def desired_at(fraction):
        lengths = source_lengths+fraction*output['bond_correction'].double()
        angles = source_angles+fraction*output['angle_correction'].double()
        phi = (source_phi+fraction*output['torsion_correction'].double())[sample['source_torsion_mask']]
        return torch.cat((lengths/.01, torch.cos(angles)/math.radians(.5),
                          torch.sin(phi)/math.radians(5.),torch.cos(phi)/math.radians(5.)))
    x = source
    differentiable = torch.is_grad_enabled()
    for step in range(3*steps):
        # Homotopy follows the shortest requested torsion arc, avoiding the
        # antipodal stationary point of sin/cos residuals at a 180-degree change.
        desired = desired_at(min(1.,(step+1)/max(1,steps//2)))
        residual = desired-q_values(x,sample)
        if step>=steps and float(residual.detach().square().mean())<=.01:
            break
        with torch.enable_grad():
            jac = torch.autograd.functional.jacobian(lambda y:q_values(y,sample),x,
                    vectorize=True,create_graph=differentiable).reshape(-1,x.numel())
        gram = jac.T@jac+1e-3*torch.eye(x.numel(),dtype=x.dtype,device=x.device)
        dx = torch.linalg.solve(gram,jac.T@residual).reshape_as(x)
        # Bound each molecule's step smoothly by its largest atomic motion.
        size = dx.norm(dim=-1).max().clamp_min(1e-12)
        dx = dx * (.25/size).clamp(max=1.)
        # Discrete line search chooses a branch; differentiation follows the
        # selected update and the live Jacobian, not detached geometry steps.
        with torch.no_grad():
            factors=(1.,.5,.25,.125,.0625,0.)
            scores=[float((desired.detach()-q_values(x.detach()+factor*dx.detach(),sample)).square().mean())
                    for factor in factors]
            factor=factors[min(range(len(scores)),key=lambda i:scores[i] if math.isfinite(scores[i]) else float('inf'))]
        x = x + factor*dx
    residual = (desired_at(1.)-q_values(x,sample)).square().mean()
    return x, residual


class TorsionRefiner(nn.Module):
    def __init__(self, hidden=96, quintets=False):
        super().__init__()
        self.config = dict(hidden=hidden,quintets=quintets)
        self.base = GeometryRefiner(hidden=hidden,layers_per_step=3,refinement_steps=1,
                                   n_rbf=16,cutoff=5.,dropout=.05,one_three_edges=True,
                                   triplet_messages=True,one_four_edges=True,quartet_messages=True)
        self.quintets = quintets
        self.quintet_mlp = nn.Sequential(nn.Linear(hidden+4,hidden),nn.SiLU(),nn.Linear(hidden,hidden)) if quintets else None
        self.quintet_norm = nn.LayerNorm(hidden) if quintets else None
        self.torsion_head = nn.Sequential(nn.Linear(4*hidden+6,hidden),nn.SiLU(),
                                         nn.Linear(hidden,hidden//2),nn.SiLU(),nn.Linear(hidden//2,1))
        self.reset_heads()

    def reset_heads(self):
        for head in (self.base.bond_head,self.base.angle_head,self.torsion_head):
            for layer in head:
                if isinstance(layer,nn.Linear):
                    layer.reset_parameters()
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self,s):
        result = self.base(s['z'],s['mass'],s['descriptors'],s['source'],s['bonds'],s['bond_orders'],
                           s['angles'],s['hydrogen_bonds'],s['hydrogen_bond_features'],s['batch'],
                           s['quartets'],return_features=True)
        features, orders = result.pop('node_features'), result.pop('order_matrix')
        phi = s['source_torsion']
        neighboring_sine = torch.zeros_like(phi)
        if self.quintets and s['quintets'].numel():
            paths, pair = s['quintets'], s['quintet_torsions']
            p1,p2 = phi[pair[:,0]],phi[pair[:,1]]
            geometry = torch.stack((torch.cos(p1)+torch.cos(p2),
                                    (torch.cos(p1)-torch.cos(p2)).abs(),
                                    torch.sin(p1)*torch.sin(p2),
                                    (s['source'][paths[:,0]]-s['source'][paths[:,-1]]).norm(dim=-1)/5.),-1)
            message = self.quintet_mlp(torch.cat((features[paths].mean(1),geometry),-1))
            update,count = torch.zeros_like(features),torch.zeros_like(features[:,:1])
            for column in range(5):
                update.index_add_(0,paths[:,column],message)
                count.index_add_(0,paths[:,column],torch.ones_like(count[paths[:,column]]))
            features = self.quintet_norm(features+update/count.clamp_min(1))
            n = torch.zeros_like(phi)
            for a,b in ((0,1),(1,0)):
                neighboring_sine.index_add_(0,pair[:,a],torch.sin(phi[pair[:,b]]))
                n.index_add_(0,pair[:,a],torch.ones_like(phi[pair[:,a]]))
            neighboring_sine = neighboring_sine/n.clamp_min(1)
            # The extra context conditions all three output heads.
            i,j = s['bonds'].unbind(1)
            bond_input = torch.cat((features[i]+features[j],(features[i]-features[j]).abs(),
                                   ((s['source'][i]-s['source'][j]).norm(dim=-1)/5.)[:,None],s['bond_orders'][:,None]),-1)
            result['bond_correction'] = .1*torch.tanh(self.base.bond_head(bond_input).squeeze(-1))
            if s['angles'].numel():
                i,j,k = s['angles'].unbind(1)
                a,b = s['source'][i]-s['source'][j],s['source'][k]-s['source'][j]
                geometry = torch.stack((F.cosine_similarity(a,b,dim=-1),(a.norm(dim=-1)+b.norm(dim=-1))/5.,
                                        (a.norm(dim=-1)-b.norm(dim=-1)).abs()/5.,
                                        orders[j,i]+orders[j,k],(orders[j,i]-orders[j,k]).abs()),-1)
                result['angle_correction'] = math.radians(10.)*torch.tanh(self.base.angle_head(
                    torch.cat((features[j],features[i]+features[k],(features[i]-features[k]).abs(),geometry),-1)).squeeze(-1))
        if s['torsion_quartets'].numel():
            i,j,k,l = s['torsion_quartets'].unbind(1)
            invariant = torch.cat((features[i]+features[l],(features[i]-features[l]).abs(),
                                   features[j]+features[k],(features[j]-features[k]).abs(),
                                   torch.stack((torch.cos(phi),(s['source'][i]-s['source'][l]).norm(dim=-1)/5.,
                                                orders[i,j]+orders[k,l],orders[j,k]),-1)),-1)
            odd = torch.stack((torch.sin(phi),neighboring_sine),-1)
            # Signed torsion delta reverses under reflection; head is odd by construction.
            raw = .5*(self.torsion_head(torch.cat((invariant,odd),-1))-
                       self.torsion_head(torch.cat((invariant,-odd),-1))).squeeze(-1)
            result['torsion_correction'] = math.pi*torch.tanh(raw)*s['source_torsion_mask']
        else:
            result['torsion_correction'] = s['source'].new_empty(0)
        return result


def objective(model,s,rmsd_weight=.1,steps=12):
    output = model(s)
    internal,_ = internal_coordinate_loss(output,s,bond_scale=.001,angle_scale_degrees=.1,
                                          angle_weight=2.,regularization_bond_scale=.01,
                                          regularization_angle_scale_degrees=.5)
    mask = s['torsion_loss_mask']
    delta = wrap(s['target_torsion']-s['source_torsion'])
    err = wrap(output['torsion_correction']-delta)[mask]
    torsion = F.smooth_l1_loss(err/math.radians(1.),torch.zeros_like(err),beta=1.) if err.numel() else internal*0
    reconstructed,residual = reconstruct(s,output,steps)
    mse = aligned_mse(reconstructed,s['target'].double())
    loss = internal + .5*torsion + rmsd_weight*mse/.01**2 + .01*residual
    return loss, output, reconstructed
