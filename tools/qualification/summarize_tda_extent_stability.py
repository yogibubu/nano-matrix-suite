#!/usr/bin/env python3
"""Summarize fixed-state extent diagnostics without fitting or energy reassignment."""
from pathlib import Path
import csv,json,math
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'docs/reports/tda_extent_stability_20261022'


def read(name):return json.loads((OUT/name).read_text())
def full(d,beta=.5):return next(t for t in d['trials'] if t['window']=='full' and t['beta']==beta)
def find(matches,key,value):return next(m for m in matches if m[key]==value)


def main():
    rows=[];basis_rows=[];window_rows=[];diag={}
    for system in ('uracil','pyridine','pyrrole'):
        tz=read(f'{system}_avtz/result.json');dz=read(f'{system}_avdz/result.json')
        cross=next(t for t in read(f'{system}_avdz_avtz_overlap.json')['trials'] if t['beta']==.5)['matches']
        targets=[t for t in full(tz)['assignments'] if t['resolved']]
        for target in targets:
            rt=target['reference_root']
            match=find(cross,'reference_root',rt);rd=match['root']
            basis_rows.append(dict(system=system,target=target['metadata_index'],family=target['family'],left='avdz',right='avtz',**match))
            roots={'avtz':rt,'avdz':rd}
            datasets={'avtz':tz,'avdz':dz}
            if system=='uracil':
                extra=read('uracil_extra/result.json');excross=next(t for t in read('uracil_avdz_extra_overlap.json')['trials'] if t['beta']==.5)['matches'];em=find(excross,'root',rd)
                roots['extra']=em['reference_root'];datasets['extra']=extra
                basis_rows.append(dict(system=system,target=target['metadata_index'],family=target['family'],left='avdz',right='extra',**em))
            for basis,d in datasets.items():
                k=roots[basis];t=full(d);fmatch=find(d['filter_matches'],'root',k);j=fmatch['reference_root'];old=full(d,0.)
                row=dict(system=system,basis=basis,target=target['metadata_index'],family=target['family'],root=k,baseline_root=j,tbe_ev=target['tbe_ev'],energy_ev=t['energies_ev'][k-1],baseline_ev=old['energies_ev'][j-1],filter_overlap=fmatch['overlap'],filter_margin=fmatch['two_sided_margin'],filter_reliable=fmatch['reliable'])
                row['error_ev']=row['energy_ev']-row['tbe_ev'];row['baseline_error_ev']=row['baseline_ev']-row['tbe_ev'];rows.append(row)
                for w in d['trials'][2:]:
                    wm=find(w['matches'],'reference_root',k)
                    window_rows.append(dict(system=system,basis=basis,target=target['metadata_index'],family=target['family'],window_ev=w['window'],virtuals=w['virtuals'],full_virtuals=t['virtuals'],**wm,accepted=bool(wm['reliable'] and abs(wm['difference_ev'])<=.05)))
                if system=='uracil' and target['family']=='rydberg':
                    db=old['descriptors'][j-1];da=t['descriptors'][k-1]
                    diag[basis]=dict(**row,before=old['components'][j-1],after=t['components'][k-1],frozen_filtered=d['filtered_operator_on_undamped_states'][j-1],baseline_on_filtered=d['baseline_operator_on_filtered_states'][k-1],before_extent=old['extent_diagnostics'][j-1],after_extent=t['extent_diagnostics'][k-1],hole_radius_before_bohr=math.sqrt(db['hole_variance_bohr2']),hole_radius_after_bohr=math.sqrt(da['hole_variance_bohr2']),particle_radius_before_bohr=math.sqrt(db['particle_variance_bohr2']),particle_radius_after_bohr=math.sqrt(da['particle_variance_bohr2']),hole_parity_before=db['hole_parity'],hole_parity_after=da['hole_parity'],particle_parity_before=db['particle_parity'],particle_parity_after=da['particle_parity'],independently_classified_rydberg_roots=[a['reference_root'] for a in t['assignments'] if a['family']=='rydberg' and a['resolved']])
    groups=[]
    for system,basis in sorted(set((r['system'],r['basis']) for r in window_rows)):
        for window in (10,20,40,80):
            rr=[r for r in window_rows if r['system']==system and r['basis']==basis and r['window_ev']==window and r['family']=='rydberg']
            groups.append(dict(system=system,basis=basis,window_ev=window,states=len(rr),max_abs_energy_change_ev=max(abs(r['difference_ev']) for r in rr),min_overlap=min(r['overlap'] for r in rr),unreliable=sum(not r['reliable'] for r in rr),all_accepted=all(r['accepted'] for r in rr),virtuals=rr[0]['virtuals'],full_virtuals=rr[0]['full_virtuals']))
    payload=dict(protocol=read('protocol.json'),states=rows,basis_comparisons=basis_rows,virtual_groups=groups,uracil_diagnostics=diag,all_jobs_complete=all(read(f'{s}_{b}/result.json')['complete'] for s,b in [('uracil','avdz'),('uracil','avtz'),('uracil','extra'),('pyridine','avdz'),('pyridine','avtz'),('pyrrole','avdz'),('pyrrole','avtz')]),target_anchor='Resolved aug-cc-pVTZ beta=.5 targets, then maximum-overlap propagation across bases and windows. Family ordinal is not used to relabel roots across bases.',extra_diffuse_caveat='New lower diffuse roots appear; original target is tracked by cross-basis overlap, not replaced with the first independently classified Rydberg root. Ground-state overlap linear dependence removes 7 AO directions; exact basis and SCF metadata archived.',no_parameters_fitted=True)
    (OUT/'summary.json').write_text(json.dumps(payload,indent=2)+'\n')
    for name,rr in [('states',rows),('windows',window_rows),('basis',basis_rows)]:
        keys=list(dict.fromkeys(k for r in rr for k in r))
        with (OUT/f'{name}.csv').open('w') as f:
            w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rr)
    print(json.dumps(dict(uracil=diag,virtual_groups=groups),indent=2))

if __name__=='__main__':main()
