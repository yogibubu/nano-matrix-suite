"""Compare harmonic GVPT2 and contracted three-dimensional DVR on one quartic field."""
import argparse
from collections import Counter
from itertools import combinations_with_replacement, product
import json
from math import factorial
from functools import reduce
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from matrix_dvr.sine_galerkin import sine_product_quadrature

from check_formamide_nh_lam import fixed_solve, labels, sha
from full_metric_benchmark_common import require_compute_host
from matrix_pdvci.algebraic import GradedBosonOperator, PDVCI
from matrix_pdvci.mixed_algebraic import matrix_coordinate_terms, mixed_vp2td_reference
from matrix_pdvci.runtime import coefficient_memory_policy
from matrix_pdvci.vp2td_input import load_reference, save_reference
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, _modalize_sonic_field

CM = 219474.6313705
LAM = (0, 2, 3)
def small_modes(lam):
    return tuple(i for i in range(12) if i not in lam)


MOMENTS = ('mu0', 'mu1', 'mu2', 'character10', 'character11')


def field_operators(path, lam):
    sam = small_modes(lam)
    with np.load(path) as d:
        field = SonicVPT2Input(*(d[k] for k in ('f2','f3','f4','g0','g1','g2')), 0.)
        frequencies, modal_map, *_ = _modalize_sonic_field(field)
        displacement = modal_map / (np.sqrt(frequencies * CM) / HESSIAN_EIGENVALUE_TO_CM)[None, :]
        hybrid = displacement.copy()
        if len(lam) > 1:
            hybrid[:, lam] = np.eye(12)[:, lam]
        inverse = np.linalg.inv(hybrid)
        f2 = CM * (hybrid.T @ d['f2'] @ hybrid)
        f3 = CM * np.einsum('abc,ai,bj,ck->ijk', d['f3'], hybrid,hybrid,hybrid,optimize=True)
        f4 = CM * np.einsum('abcd,ai,bj,ck,dl->ijkl',d['f4'],hybrid,hybrid,hybrid,hybrid,optimize=True)
        factor = HESSIAN_EIGENVALUE_TO_CM**2 / CM
        g0 = factor * (inverse @ d['g0'] @ inverse.T)
        g1 = factor * np.einsum('ia,jb,abc,ck->ijk',inverse,inverse,d['g1'],hybrid,optimize=True)
        g2 = factor * np.einsum('ia,jb,abcd,ck,dl->ijkl',inverse,inverse,d['g2'],hybrid,hybrid,optimize=True)
        dipoles = (
            d['mu1'] @ hybrid,
            np.einsum('cab,ai,bj->cij',d['mu2'],hybrid,hybrid,optimize=True),
            np.einsum('dabc,ai,bj,ck->dijk',d['mu3'],hybrid,hybrid,hybrid,optimize=True),
        )
    w = frequencies[list(sam)]
    np.testing.assert_allclose(f2[np.ix_(sam,sam)],np.diag(w),atol=1e-7,rtol=0)
    # The partial curvilinear projection can leave a small constant metric
    # correction in the harmonic block, which is restored in full_reference.
    np.testing.assert_allclose(g0[np.ix_(sam,sam)],np.diag(w),
                               atol=1e-5 if len(lam)==2 else 1e-7,rtol=0)
    return w, (f2,f3,f4), (g0,g1,g2), dipoles, hybrid


def pure_lam_metric(kinetic, points, lam):
    g0, g1, g2 = (a[np.ix_(*([lam]*a.ndim))] for a in kinetic)
    return (g0 + np.einsum('ijk,nk->nij',g1,points,optimize=True)
            + np.einsum('ijkl,nk,nl->nij',g2,points,points,optimize=True)/2)


def potential_terms(tensor, projection, lam, sam, mixed_only=False):
    degree = tensor.ndim
    for indices in combinations_with_replacement(range(12),degree):
        if mixed_only and all(i in lam for i in indices):
            continue
        counts = Counter(indices)
        value = float(tensor[indices])/np.prod([factorial(n) for n in counts.values()])
        if abs(value) <= 1e-10:
            continue
        words = tuple((j,'_'.join('q'*counts[i])) for j,i in enumerate(sam) if counts[i])
        yield value*projection.project(None,None,tuple(counts[i] for i in lam)), words


def metric_terms(tensor, projection, lam, sam, *, include_constant_sam=False):
    degree = tensor.ndim-2
    for i,j in product(range(12),repeat=2):
        for coords in combinations_with_replacement(range(12),degree):
            if all(k in lam for k in (i,j,*coords)):
                continue
            if degree == 0 and i in sam and j in sam and not include_constant_sam:
                continue
            counts = Counter(coords)
            value = .5*float(tensor[(i,j,*coords)])/np.prod([factorial(n) for n in counts.values()])
            if abs(value) <= 1e-10:
                continue
            words = []
            for pos,k in enumerate(sam):
                word = (['p'] if k==i else []) + ['q']*counts[k] + (['p'] if k==j else [])
                if word:
                    words.append((pos,'_'.join(word)))
            left = lam.index(i) if i in lam else None
            right = lam.index(j) if j in lam else None
            yield value*projection.project(left,right,tuple(counts[k] for k in lam)),tuple(words)


class PrunedSineMoments:
    """Retain low 1D eigenfunctions, then project ordered integrals."""
    def __init__(self, force, kinetic, shape, bounds, keep, lam):
        dimensions = len(lam)
        self.shape = tuple(shape)
        self.counts = tuple(n+10 for n in shape)
        self.quadrature = tuple(2*n+8 for n in self.counts)
        self.axis = []
        self.cache = {}
        for a, bound, count, nq, take in zip(lam,bounds,self.counts,self.quadrature,self.shape,strict=True):
            rule = sine_product_quadrature([bound],[count],[nq])
            x = rule['points'][:,0]
            u, p = rule['values'], rule['momenta'][:,0]
            v = .5*force[0][a,a]*x*x + force[1][a,a,a]*x**3/6 + force[2][a,a,a,a]*x**4/24
            g = kinetic[0][a,a]+kinetic[1][a,a,a]*x+.5*kinetic[2][a,a,a,a]*x*x
            h = u.T @ (v[:,None]*u) + .5*(p.conj().T @ (g[:,None]*p)).real
            _, vectors = eigh(h,subset_by_index=(0,take-1))
            self.axis.append((x,u@vectors,p@vectors))
        size = int(np.prod(self.shape))
        h = np.zeros((size,size),float)
        for degree, tensor in enumerate(force,2):
            for ids in combinations_with_replacement(range(dimensions),degree):
                c = Counter(ids)
                coefficient = tensor[tuple(lam[i] for i in ids)]/np.prod([factorial(v) for v in c.values()])
                if coefficient:
                    h += coefficient*self.primitive(None,None,tuple(c[i] for i in range(dimensions))).real
        for degree, tensor in enumerate(kinetic):
            for i,j in product(range(dimensions),repeat=2):
                for ds in combinations_with_replacement(range(dimensions),degree):
                    c = Counter(ds)
                    coef = .5*tensor[tuple(lam[k] for k in (i,j,*ds))]/np.prod([factorial(v) for v in c.values()])
                    if coef:
                        h += coef*self.primitive(i,j,tuple(c[k] for k in range(dimensions))).real
        self.levels,self.vectors=eigh(h,subset_by_index=(0,keep-1))
        self.max_residual = float(np.max(np.linalg.norm(h@self.vectors-self.vectors*self.levels,axis=0)))
        tails=[]
        for j,(x,u,_) in enumerate(self.axis):
            mask = abs(x)> .9*max(abs(bounds[j]))
            matrices=[v[mask].T@v[mask] if i==j else np.eye(v.shape[1])
                      for i,(_,v,_) in enumerate(self.axis)]
            op=reduce(np.kron, matrices)
            tails.append(np.sum(self.vectors*(op@self.vectors),axis=0))
        self.outer_probabilities=np.array(tails)

    def primitive(self,left,right,powers):
        matrices=[]
        for j,(x,u,p) in enumerate(self.axis):
            a=p if left==j else u
            b=p if right==j else u
            matrices.append(a.conj().T@((x**powers[j])[:,None]*b))
        return reduce(np.kron, matrices)

    def project(self,left,right,powers):
        if left is None and right is None and not any(powers):
            return np.eye(self.vectors.shape[1])
        key=left,right,powers
        if key not in self.cache:
            self.cache[key]=self.vectors.T@self.primitive(left,right,powers)@self.vectors
        return self.cache[key]


def full_reference(field, shape, bounds, out, keep, lam):
    sam = small_modes(lam)
    w, force, kinetic, mu, hybrid = field_operators(field, lam)
    if len(lam) == 1:
        # Intersect the GVPT2 normal-mode line with the original physical box.
        direction = abs(hybrid[list(LAM),lam[0]])
        active = direction > 1e-12
        extent = float(np.min(np.max(abs(bounds), axis=1)[active] / direction[active]))
        bounds = np.array([[-extent, extent]])
    else:
        # Keep the original multidimensional curvilinear domain along the
        # selected axes, with omitted coordinates represented perturbatively.
        bounds = bounds[[LAM.index(i) for i in lam]]
    reduced = PrunedSineMoments(force, kinetic, shape, bounds, keep, lam)
    quad = reduced.quadrature
    levels, vectors = reduced.levels, reduced.vectors
    residual = reduced.max_residual
    outskirts = reduced.outer_probabilities.sum(axis=0)
    mesh = np.stack(np.meshgrid(*(x for x, _, _ in reduced.axis), indexing='ij'), axis=-1).reshape(-1, len(lam))
    metric_min = float(np.min(np.linalg.eigvalsh(pure_lam_metric(kinetic, mesh, lam))))
    if metric_min <= 0:
        raise ValueError('The pure-LAM metric is not positive in the box')
    np.savez(out/'lam_pruned_dvr.npz', levels=levels, vectors=vectors, bounds=bounds, shape=shape)
    print('PRUNED_LAM_DVR', shape, levels[:6], levels[-1], outskirts[:4], flush=True)

    first = list(potential_terms(force[1],reduced,lam,sam,mixed_only=True))
    # The pure SAM quadratic block is already diagonal. Preserve the
    # roundoff-sized residual SAM/LAM force cross block explicitly.
    for i in lam:
        for j in sam:
            first.append((force[0][i,j]*reduced.project(None,None,tuple(int(i==k) for k in lam)),
                          ((sam.index(j),'q'),)))
    first.extend(metric_terms(kinetic[0],reduced,lam,sam))
    if len(lam) == 2:
        residual_g0 = np.zeros_like(kinetic[0])
        metric_residual = kinetic[0][np.ix_(sam,sam)] - np.diag(w)
        residual_g0[np.ix_(sam,sam)] = np.where(abs(metric_residual) > 1e-7, metric_residual, 0.)
        first.extend(metric_terms(residual_g0,reduced,lam,sam,include_constant_sam=True))
    first.extend(metric_terms(kinetic[1],reduced,lam,sam))
    second = (*potential_terms(force[2],reduced,lam,sam,mixed_only=True), *metric_terms(kinetic[2],reduced,lam,sam))
    compile_terms = lambda terms:matrix_coordinate_terms(len(w),keep,terms)
    props = {f'mu{i}':GradedBosonOperator(*(compile_terms(potential_terms(t[i],reduced,lam,sam)) for t in mu))
             for i in range(3)}
    for i in (10,11):
        linear = compile_terms(((np.eye(keep),((sam.index(i),'q'),)),))
        zero = type(linear).zero(len(w),keep)
        props[f'character{i}'] = GradedBosonOperator(linear,zero,zero)
    reference = mixed_vp2td_reference(w,levels[:keep],compile_terms(first),compile_terms(second),
                                      properties=props,resonance_window_cm=200.,
                                      defer_properties=True,
                                      progress=lambda msg,**kw:print(msg,kw,flush=True))
    audit = dict(field_sha256=sha(field),basis=shape,quadrature=quad,bounds=bounds.tolist(),keep=keep,
                 lam_gap_cm=(levels[:keep]-levels[0]).tolist(),max_dvr_residual_cm=residual,
                 outer_tenth_probability=outskirts.tolist(),
                 clamped_metric_min_eigenvalue=metric_min, pruned_1d=True, lam_indices=lam)
    return reference,audit


def follow(reference, lam, thresholds=(.1,.05,.025)):
    sam = small_modes(lam)
    vacuum = (0,)*reference.state_dimension
    seeds = (vacuum,*(tuple(int(k==sam.index(i)+1) for k in range(len(vacuum))) for i in (10,11)))
    previous = None
    rows = []
    for threshold in thresholds:
        solver = PDVCI(reference,seeds,promoted_contact_pairs=(),resonance_expansion='targeted',
                       resonance_seed_states=seeds,resonance_membership_threshold=threshold,
                       resonance_coupling_tolerance_cm=1e-8,max_states=256)
        result = fixed_solve(reference,solver.states)
        roots,row = labels(result,vacuum,previous)
        row.update(threshold=threshold,product_count=len(solver.states))
        previous = result,roots
        rows.append(row)
        print('NH_BANDS',json.dumps(row),flush=True)
    return rows


def harmonic_control(root, out):
    """Check the oscillator limit of the algebraic operator against GVPT2."""
    from matrix_pdvci.algebraic import algebraic_vp2td_reference, coordinate_terms
    from matrix_trinity.curvilinear_vpt2 import _canonical_cubic_terms, _canonical_quartic_terms

    host = require_compute_host()
    source = root/'common_curvilinear_field.npz'
    with np.load(source) as data:
        field = SonicVPT2Input(*(data[key] for key in ('f2','f3','f4','g0','g1','g2')),0.)
        w, _, f3, f4, g1, g2 = _modalize_sonic_field(field)

    def compile_terms(terms):
        return coordinate_terms(len(w), ((coefficient, tuple((i, '_'.join(word)) for i, word in words))
                                          for words, coefficient in terms))

    first = compile_terms(_canonical_cubic_terms(f3,g1,0.))
    second = compile_terms(_canonical_quartic_terms(f4,g2))
    zero = (0,)*len(w)
    seeds = (zero, *(tuple(int(j==i) for j in range(len(w))) for i in (10,11)))
    rows = []
    for window in (1e-8,200.):
        reference = algebraic_vp2td_reference(w,first,second,resonance_window_cm=window)
        solver = PDVCI(reference,seeds,promoted_contact_pairs=(),resonance_expansion='targeted',
                       resonance_seed_states=seeds,resonance_membership_threshold=.025,
                       resonance_coupling_tolerance_cm=1e-8,max_states=256)
        result = fixed_solve(reference,solver.states)
        weights = abs(result.vectors[[result.states.index(seed) for seed in seeds]])**2
        from matrix_pdvci.recycled_roots import assign_roots_by_overlap_and_character
        roots,_ = assign_roots_by_overlap_and_character(weights)
        origins = (result.energies_cm[roots[1:]]-result.energies_cm[roots[0]]).tolist()
        rows.append(dict(window_cm=window,origins_cm=origins,weights=weights[np.arange(3),roots].tolist(),
                         product_count=len(solver.states)))
        print('HARMONIC_LIMIT',rows[-1],flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(host=host,field_sha256=sha(source),rows=rows),indent=2)+'\n')


def prepare_reference(root, out, shape, wall_scale, keep, lam):
    out.mkdir(parents=True,exist_ok=True)
    archive = out/'reference'
    if (archive/'reference.json').exists():
        return load_reference(archive, properties=MOMENTS)
    source = Path.home()/'pdvci-vscf-20261027/experiments/20261028_formamide_zaff/wagging_high_level/expanded_surface.npz'
    with np.load(source) as data:
        bounds = np.array([(float(data[f'q{i}'].min()),float(data[f'q{i}'].max())) for i in (1,2,3)])
    bounds *= wall_scale
    ref,audit = full_reference(root/'common_curvilinear_field.npz',shape,bounds,out,keep,lam)
    save_reference(archive,ref,provenance=audit,storage='directory',include_native=False)
    return ref,audit


def main(root,out,shape,wall_scale,keep,lam):
    host = require_compute_host()
    with coefficient_memory_policy(10*1024**3):
        ref,audit = prepare_reference(root,out,shape,wall_scale,keep,lam)
        rows = follow(ref, lam)
    report = dict(host=host,provenance=audit,rows=rows,promotions=0)
    (out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--shape',type=int,nargs='+')
    parser.add_argument('--one-mode',type=int,choices=LAM)
    parser.add_argument('--wall-scale',type=float,default=1.)
    parser.add_argument('--keep',type=int)
    parser.add_argument('--harmonic-control',action='store_true')
    args = parser.parse_args()
    if args.harmonic_control:
        harmonic_control(args.root,args.out)
    else:
        lam = LAM if args.one_mode is None else (args.one_mode,)
        shape = tuple(args.shape or ((10,12,14) if len(lam)==3 else (20,)))
        keep = args.keep if args.keep is not None else (48 if len(lam)==3 else 16)
        if len(shape)!=len(lam) or not 0<keep<=np.prod(shape):
            parser.error('Supply one positive contraction per DVR coordinate and enough products')
        main(args.root,args.out,shape,args.wall_scale,keep,lam)
