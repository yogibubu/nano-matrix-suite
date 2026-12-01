#!/usr/bin/env python3
"""Common-cohort maximum errors for the optional extent filter inside K."""
import json,csv,statistics,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'docs/reports/tda_extent_kernel_20261022'


def main():
    protocol=json.loads((OUT/'protocol.json').read_text());rows=[];checks={};reassignments={}
    for system in protocol['systems']:
        d=json.loads((OUT/system/'result.json').read_text());trials=d['trials']
        checks[system]=dict(origin_error_bohr2=d['origin_invariance_error_bohr2'],max_residual_hartree=max(t['max_residual_hartree'] for t in trials),max_symmetry_error=max(t['symmetry_bilinear_error'] for t in trials))
        reassignments[system]={str(t['beta']):[a['metadata_index'] for a in t['assignments'] if a['resolved']] for t in trials}
        for a in d['baseline_assignments']:
            row=dict(system=system,target=a['metadata_index'],family=a['family'],tbe_ev=a['tbe_ev'],baseline_resolved=a['resolved'],predictions={})
            if a['resolved']:
                for t in trials:
                    match=next((m for m in t['matched_to_original'] if m['reference_root']==a['reference_root'] and m['reliable']),None)
                    if match:
                        k=match['root']-1;e=t['roots_ev'][k]
                        row['predictions'][str(t['beta'])]=dict(energy_ev=e,error_ev=e-a['tbe_ev'],strength=t['oscillator_strengths'][k],match=match)
            row['common_all_betas']=len(row['predictions'])==len(protocol['betas']);rows.append(row)
    def metrics(sample):
        out={'states':len(sample)}
        for beta in protocol['betas']:
            es=[r['predictions'][str(beta)]['error_ev'] for r in sample]
            worst=max(zip(sample,es),key=lambda item:abs(item[1])) if es else None
            out[str(beta)]=dict(mae_ev=statistics.mean(map(abs,es)) if es else None,max_abs_error_ev=max(map(abs,es),default=None),worst_state=dict(system=worst[0]['system'],target=worst[0]['target'],error_ev=worst[1]) if worst else None)
        return out
    common=[r for r in rows if r['common_all_betas']]
    groups={family:metrics([r for r in common if (r['family']=='rydberg')==(family=='rydberg')]) for family in ('rydberg','valence')}
    molecules={system:{family:metrics([r for r in common if r['system']==system and (r['family']=='rydberg')==(family=='rydberg')]) for family in ('rydberg','valence')} for system in protocol['systems']}
    payload=dict(protocol=protocol,groups=groups,by_molecule=molecules,rows=rows,numerical_checks=checks,independent_character_reassignments=reassignments,
        note='Fixed beta grid, no coefficient fitted or chosen automatically. Maximum errors use the same original assigned states with reliable overlap matches at every beta. Kernel changes eigenvectors and oscillator strengths. Missing original assignments remain outside this cohort even if independent reclassification resolves them. No blind validation or nuclear derivative claim.',
        source_sha256={name:hashlib.sha256((ROOT/'tools/qualification'/name).read_bytes()).hexdigest() for name in ('qualify_tda_extent_kernel.py','summarize_tda_extent_kernel.py')})
    (OUT/'summary.json').write_text(json.dumps(payload,indent=2)+'\n')
    with (OUT/'states.csv').open('w',newline='') as f:
        fields=['system','target','family','tbe_ev','baseline_resolved','common_all_betas']+[f'beta_{b}_{p}' for b in protocol['betas'] for p in ('energy_ev','error_ev','strength')]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:
            record={k:r[k] for k in fields if k in r}
            for b in protocol['betas']:
                for p in ('energy_ev','error_ev','strength'):record[f'beta_{b}_{p}']=r['predictions'].get(str(b),{}).get(p)
            w.writerow(record)
    lines=['# Extent-dependent exchange inside imported TDA','','## Model','','The modified semiempirical integral is `K_new=(I_occ tensor F) K_original (I_occ tensor F)`. The fixed ground-reference filter is `F(q)=[1+beta*max(q/q0-1,0)]^(-1/4)` in the eigenbasis of the centered virtual r^2 operator. Its center is the mean occupied orbital centroid; q0 is the largest eigenvalue of the occupied centered r^2 operator. Both are invariant to coordinate origin and occupied rotations. The full matrix function transforms covariantly under virtual rotations.','',
'Two virtual vertices yield a diagonal K attenuation proportional to inverse radius for very diffuse virtuals. There are no state-specific weights or target energies in the operator. Original Ohno Coulomb, orbital energies, Fock and a_response=.225 are fixed. Only dipoles and the AO r^2 matrix are required; no primitive basis, model-potential integrals or backend ERIs are used in production.','',
'The initial half-power control was archived separately on Oracle; its 1/radius^2 asymptotic behavior was corrected before inspecting outcome energies. This is a mathematical model amendment, not an energy fit.','',
'## Maximum errors on identical tracked states','','| Molecule / family | States | beta=0 | beta=.25 | beta=.5 | beta=1 |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for system,g in molecules.items():
        for family,v in g.items():
            if v['states']:lines.append(f"| {system} / {family} | {v['states']} | "+' | '.join(f"{v[str(b)]['max_abs_error_ev']:.4f}" for b in protocol['betas'])+' |')
    for family,v in groups.items():lines.append(f"| ALL / {family} | {v['states']} | "+' | '.join(f"{v[str(b)]['max_abs_error_ev']:.4f}" for b in protocol['betas'])+' |')
    lines+=['','Errors are eV against frozen QUEST correlated vertical energies. All 21 previously assigned Rydberg targets remain in the common cohort. Missing valence targets are retained explicitly and excluded from matched means/maxima.','',
'## Assessment','','The spatial filter improves the overall Rydberg maximum, while uracil deteriorates. Valence energies and strengths are recomputed and can change; they are not artificially frozen. No beta is selected as a universal default from this inspected six-molecule sample or this coarse grid. The beta coefficient is different from the calibrated posteriori scale.','',
'## Implementation and validation','','The optional `extent_exchange_damping` parameter modifies only K in `ImportedTDAOperator`; None or zero preserves the original operator. Positive values require electronic dipoles and `radial_second_moment_ao`. The diagonal and matrix-vector products use the same filtered K. Canonical and projected spaces are supported. The response is re-solved with original root IDs tracked by overlap. No analytic nuclear derivatives are introduced. Applying the separate posteriori extent correction on top of an already filtered K is rejected.','',
'Raw eigenvectors/filter matrices and the archived initial control remain under `/example/compute-workspace/MATRIX-runs/tda-pyridine-pyrrole-20261022-v1/docs/reports/`. Numerical residuals, Hermiticity, origin invariance, assignments and all requested targets are in `summary.json`. No external package is added to the production dependencies.','']
    (OUT/'README.md').write_text('\n'.join(lines));print(json.dumps(groups,indent=2))

if __name__=='__main__':main()
