#!/usr/bin/env python3
"""Summarize archived force-field geometries on identical molecular subsets.

No optimization or fitting occurs here. Complete attempted coverage, common
finite-geometry coverage and common converged coverage are all retained.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

METHODS = ('ZAFF0', 'GFN-FF', 'GAFF2', 'MMFF')
METRICS = ('bond_mae_angstrom', 'angle_mae_degrees', 'cartesian_rmsd_angstrom', 'dihedral_mae_degrees')


def mean(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(values) / len(values) if values else None


def finite(row):
    return all(row.get(k) is not None and math.isfinite(float(row[k])) for k in METRICS[:3])


def aggregate(rows):
    return dict(n=len(rows), converged=sum(bool(r['success']) for r in rows),
                topology_preserved=sum(r.get('topology_preserved') is True for r in rows),
                **{k:mean([r.get(k) for r in rows if k != 'dihedral_mae_degrees' or r.get('dihedral_count', 0) > 0]) for k in METRICS})


def summarize(payload):
    if not payload.get('complete'):
        raise ValueError('Cannot certify an incomplete benchmark')
    systems = sorted(payload['systems'])
    if len(set(systems)) != len(systems):
        raise ValueError('Duplicate system identifiers')
    rows = {}
    for r in payload['results']:
        key = (r['system'], r['method'])
        if key in rows:
            raise ValueError(f'Duplicate result: {key}')
        if r['system'] not in systems:
            raise ValueError(f'Unexpected system: {key}')
        rows[key] = r
    missing = [(s,m) for s in systems for m in METHODS if (s,m) not in rows]
    if missing:
        raise ValueError(f'Missing attempted records: {missing[:5]}')
    common = [s for s in systems if all(finite(rows[s,m]) for m in METHODS)]
    converged = [s for s in common if all(rows[s,m]['success'] for m in METHODS)]
    return dict(systems=systems, common_evaluable_systems=common,
                common_converged_systems=converged,
                full_set={m:dict(attempted=len(systems),
                    **aggregate([rows[s,m] for s in systems if finite(rows[s,m])])) for m in METHODS},
                common_evaluable={m:aggregate([rows[s,m] for s in common]) for m in METHODS},
                common_converged={m:aggregate([rows[s,m] for s in converged]) for m in METHODS},
                incomplete_or_nonconverged=[r for r in payload['results'] if not finite(r) or not r['success']])


def assignments(values):
    return dict(v.split('=',1) for v in values)


def fmt(value, digits):
    return '--' if value is None else f'{value:.{digits}f}'


def make_tex(report):
    text = [r'\subsection{Matched structural holdout comparisons}',
        'The original 42-molecule outer holdout and 151-structure BDPCS3 partition are kept fixed.',
        'All methods start from the same reference geometries. The archived ZAFF0 results are reused without refitting or reoptimization.',
        'The competitor calculations use the same procedures as the 300-structure comparison.',
        'Errors are means of molecular mean absolute errors; Cartesian displacements follow rigid alignment.',
        'The common-evaluable comparison includes every molecule for which all four methods return finite structural metrics at the prescribed minimization budget.',
        'The common-converged comparison additionally requires optimizer convergence for every method.',
        'Coverage and convergence are reported separately, so absent parameters and unfinished minimizations are visible.']
    for name, cohort in report['cohorts'].items():
        label = name.replace('_','-')
        title = '42-molecule outer holdout' if name == 'outer' else '151-structure BDPCS3 holdout'
        text += ['Tables~\\ref{tab:holdout-'+label+'-full-set}--\\ref{tab:holdout-'+label+'-common-converged} report the '+title+' with full coverage and both shared subsets.']
        for subset, caption in [('full_set','Method-specific coverage'), ('common_evaluable','Common evaluable subset'), ('common_converged','Common converged subset')]:
            text += [r'\begin{table}[H]',r'\centering\small',
                '\\caption{'+caption+' of the '+title+'.}',
                '\\label{tab:holdout-'+label+'-'+subset.replace('_','-')+'}',
                r'\begin{tabular}{lrrrrrr}',r'\toprule',
                r'Field & $N$ & Converged & Topology & Bond / \AA & Angle / degree & Cartesian / \AA\\',r'\midrule']
            for method in METHODS:
                d = cohort[subset][method]
                text.append(f"{method.replace('GFN-FF','GFN--FF')} & {d['n']} & {d['converged']} & {d['topology_preserved']} & {fmt(d['bond_mae_angstrom'],4)} & {fmt(d['angle_mae_degrees'],3)} & {fmt(d['cartesian_rmsd_angstrom'],4)}"+r'\\')
            text += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
        text += [r'\paragraph{Molecule membership.}',
            'The complete input and both common-subset lists, per-system failures, geometry hashes and unrounded errors are supplied in the accompanying JSON report.']
    return '\n'.join(text)+'\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort', action='append', required=True, help='NAME=complete-result.json')
    p.add_argument('--geometry-root', action='append', default=[], help='NAME=directory containing reference XYZ files')
    p.add_argument('--zaff-reference', action='append', default=[], help='NAME=original ZAFF-only result; records must be unchanged')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    roots, references = assignments(args.geometry_root), assignments(args.zaff_reference)
    report = dict(schema='ZAFF_MATCHED_STRUCTURAL_HOLDOUTS_V1', cohorts={}, provenance={})
    for name, filename in assignments(args.cohort).items():
        path = Path(filename); data = json.loads(path.read_text())
        report['cohorts'][name] = summarize(data)
        prov = dict(source_file=path.name,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if name in references:
            parent = Path(references[name]); original = json.loads(parent.read_text())
            old = {r['system']:r for r in original['results'] if r['method']=='ZAFF0'}
            new = {r['system']:r for r in data['results'] if r['method']=='ZAFF0'}
            if old != new:
                raise ValueError(f'{name}: archived ZAFF0 records changed')
            prov.update(zaff_records_unchanged=True,zaff_reference_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
        if name in roots:
            prov['geometry_sha256']={s:hashlib.sha256((Path(roots[name])/(s+'.xyz')).read_bytes()).hexdigest() for s in data['systems']}
        report['provenance'][name]=prov
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    args.output.with_suffix('.tex').write_text(make_tex(report))


if __name__=='__main__':main()
