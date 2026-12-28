"""Fit a fixed authorized E/G batch to a frozen native parent; no QM launches.

Partitions and native columns are fixed before opening excluded observations.
Previously cached training E/G may be reused, without displaced Hessians.
"""
import argparse, hashlib, json, os, socket
from pathlib import Path


def read_cached_observations(path, columns, *, reuse_hessians=True):
    """Reuse available analytic observations; missing H never becomes a zero target."""
    import numpy as np
    with np.load(path) as z:
        e,g,y,dy=z['e'][columns],z['g'][:,columns],float(z['y']),z['dy']
        size=g.shape[0]
        if reuse_hessians and {'h','ddy'} <= set(z.files):
            h,ddy=z['h'][:,:,columns],z['ddy']
        else:
            h=np.zeros((size,size,len(columns)))
            ddy=np.full((size,size),np.nan)
    return e,g,h,y,dy,ddy


def cached_partitions(split):
    training_keys = list(split['training'])
    validation_keys = list(split.get('cached_validation', ()))
    if (len(set(training_keys)) != len(training_keys) or
            len(set(validation_keys)) != len(validation_keys) or
            set(training_keys) & set(validation_keys)):
        raise ValueError('Unique disjoint archived training and validation keys required')
    return training_keys, validation_keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    c = json.loads(Path(parser.parse_args().config).read_text())
    if socket.getfqdn() != c['compute_host']:
        raise RuntimeError('Wrong compute host')
    os.environ.update(OPENBLAS_NUM_THREADS='4', OMP_NUM_THREADS='4')
    import numpy as np
    from matrix_chem import BOHR_TO_ANGSTROM, kabsch_rotation
    from matrix_gaussian.fchk import read_gaussian_fchk_point_result
    from matrix_architect.native_product_response import NativeProductResponse, load_native_product_evaluator
    from matrix_architect.primitive_pes_fit import fit_primitive_pes_hierarchy, check_primitive_reference_response
    out = Path(c['output'])
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (out/'writer.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out/'result.json').exists():
        raise RuntimeError('Completed fit preserved')
    record = json.loads(Path(c['candidate']).read_text())
    parent_record = record['frozen_parent_artifact']
    parent = load_native_product_evaluator(parent_record, coordinate_frame='reference')
    if not record['response_options'].get('reference_jet_compensation',False):
        raise ValueError('This driver requires the existing analytic two-jet compensation protocol')
    response = NativeProductResponse(record['parent_model'], record['reference_A'], **record['response_options'])
    eligible = [i for i,t in enumerate(response.terms) if sum(response.weights[j] for j in t[0]) >= 3]
    # Acquisition may use a model-only information quotient. It does not
    # authorize removing native fit functions before the physical fit.
    subset = list(range(len(eligible)))
    if c.get('use_reduced_fit_basis',False):
        basis = json.loads(Path(c['model_basis']).read_text())
        if not basis['model_only'] or basis['QM_values_consumed']:
            raise ValueError('Columns must be selected without QM values')
        subset = basis['columns']
    selected = [eligible[i] for i in subset]
    response.terms = [response.terms[i] for i in selected]
    supports = [sorted(set(t[0])) for t in response.terms]
    rows, train, valid, sources = [], [], [], []
    hessian_rows, hessian_targets = [], []
    reuse_hessians = c.get("reuse_cached_hessians",True)
    archived_report = Path(c["cached_designs"])/"result.json"
    excluded = set(json.loads(archived_report.read_text()).get("excluded_training_symmetry_equivalents",[])) if archived_report.exists() else set()
    split = json.loads(Path(c['partition_record']).read_text())
    training_keys, validation_keys = cached_partitions(split)
    for role, keys, partition in (('training', training_keys, train),
                                  ('validation', validation_keys, valid)):
        for key in keys:
            if role == 'training' and key in excluded:
                continue
            path = Path(c['cached_designs'])/(key+'.npz')
            ee,gg,hh,yy,dyy,ddyy=read_cached_observations(path,subset,reuse_hessians=reuse_hessians)
            rows.append((ee,gg,yy,dyy))
            hessian_rows.append(hh)
            hessian_targets.append(ddyy)
            partition.append(len(rows)-1)
            sources.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), role='reused_'+role))
    manifest = json.loads(Path(c['batch']).read_text())
    completed = json.loads(Path(c['completed']).read_text())
    by_id = {j['id']:j for j in completed}
    frame = parent_record['input_frame']
    rotation = np.array(frame['proper_rotation'])
    for job in manifest['jobs']:
        item = by_id[job['id']]
        path = Path(item['fchk'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Completed FCHK identity changed')
        inp = Path(job['input'])
        if hashlib.sha256(inp.read_bytes()).hexdigest() != job['sha256']:
            raise ValueError('Authorized input identity changed')
        lines = inp.read_text().splitlines()
        first = next(i for i,l in enumerate(lines) if l.strip() == c['charge_multiplicity']) + 1
        target = np.array([[float(v) for v in l.split()[1:4]] for l in lines[first:first+len(c['symbols'])]])
        data = read_gaussian_fchk_point_result(path)
        if list(data.atomic_numbers) != record['atomic_numbers']:
            raise ValueError('Atom identity/order differs')
        xyz = np.asarray(data.cartesian_coordinates_bohr).reshape(-1,3)*BOHR_TO_ANGSTROM
        align = kabsch_rotation(xyz, target)
        aligned = (xyz-xyz.mean(0))@align+target.mean(0)
        if np.max(abs(aligned-target)) > 1e-7:
            raise ValueError('FCHK geometry differs from authorized geometry')
        xyz = (target-frame['source_center_A'])@rotation+frame['target_center_A']
        grad = (np.asarray(data.cartesian_gradient_hartree_per_bohr).reshape(-1,3)@align@rotation).ravel()
        e,g,_ = response.evaluate(xyz)
        base = parent(xyz)
        rows.append((e,g,float(data.total_energy_hartree)-base.energy_hartree,grad-base.gradient_hartree_per_bohr.ravel()))
        hessian_rows.append(np.zeros((g.shape[0],g.shape[0],len(subset))))
        hessian_targets.append(np.full((g.shape[0],g.shape[0]),np.nan))
        (train if job['role']=='training' else valid).append(len(rows)-1)
        sources.append(dict(path=str(path),sha256=item['sha256'],role=job['role']))
    e,g,y,dy = [np.array([row[i] for row in rows]) for i in range(4)]
    n,d,k = g.shape
    h = np.array(hessian_rows)
    ddy = np.array(hessian_targets)
    r = response.evaluate(record['reference_A'],hessian=True)
    reference = np.vstack((r[0][None,:],r[1],r[2].reshape(-1,k)))
    # The native owner already compensates the reference two-jet analytically.
    # Unit-coefficient roundoff must never be normalized into exact constraints.
    # Check the physical fitted correction after solving, as in the E/G/H owner.
    fits = fit_primitive_pes_hierarchy(e,g,h,y,dy,ddy,supports,training_indices=np.array(train),validation_indices=np.array(valid),reference_design=reference,reference_preservation='analytic_compensation',**c['fit_options'])
    result = dict(config=c,new_EG_points=len(completed),new_hessians=0,reused_EG_points=len(train)-sum(j['role']=='training' for j in manifest['jobs']),
                  reused_H_points=int(np.count_nonzero(np.isfinite(ddy).any(axis=(1,2)))),
                  reused_excluded_points=len(validation_keys),
                  excluded_archived_symmetry_equivalents=sorted(excluded),sources=sources,levels={},
                  fit_basis_policy='explicit_reduced_basis' if c.get('use_reduced_fit_basis',False) else 'full_native_support_then_prune')
    for fit in fits:
        mask = np.flatnonzero(fit.coefficients)
        saved = dict(record)
        saved.update(selected_columns=[selected[i] for i in mask],coefficients_Eh=fit.coefficients[mask].tolist(),model_level=fit.level,maximum_distinct_primitives=int(fit.level[-1]),fit_report=fit.report)
        (out/(fit.level.lower()+'.json')).write_text(json.dumps(saved,indent=2)+'\n')
        result['levels'][fit.level] = dict(report=fit.report,active_terms=len(mask),reference_defect=check_primitive_reference_response(reference,fit.coefficients))
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['levels'],indent=2),flush=True)

if __name__ == '__main__':
    main()
