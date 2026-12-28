"""Validate archived molecular states and the independent DH counting audit."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);args=p.parse_args()
    root=args.repository.resolve();docs=root/'docs/research/mr_pbe'
    data=docs/'molecular_excitation_pilot';out=docs/'dh_counting_audit'
    r=json.loads((data/'result.json').read_text());audit=json.loads((out/'audit.json').read_text())
    code=root/'examples/indole_mcpdft'
    assert r['request']['driver_sha256']==sha(code/'mr_benchmarks/run_molecular_excitations.py')
    helper=docs/'mr_benchmarks/atomic_sfaee6/executed_initial_run_atomic_sfaee.py'
    assert r['request']['energy_helper_sha256']==sha(helper)
    assert audit['driver_sha256']==sha(code/'monodeterminant_pilot/audit_dh_counting.py')
    assert r['host']==audit['host']=='Mac-2.homenet.telecomitalia.it'
    assert audit['status']=='PASS' and audit['max_total_reassembly_error_hartree']<1e-10
    for n,h in r['request']['geometry_sha256'].items():assert h==sha(code/'mr_benchmarks/geometries'/n)
    points=[]
    for path in data.glob('*/*/result.json'):
        d=json.loads(path.read_text());e=d['energies_hartree'];assert d['converged'] and abs(d['spin_square'])<1e-7
        assert abs(e['tPBE0']-.25*e['CASSCF']-.75*e['tPBE'])<1e-8
        assert abs(e['average20']-.2*e['CASSCF']-.8*e['tPBE'])<1e-8
        assert abs(e['ours20_30']-e['average20']-.1*(d['Kos']-d['Cos']))<1e-8
        points.append(str(path.relative_to(data)))
    assert len(points)==5 and len(r['rows'])==3
    models=['tPBE0','average20','ours20_30']
    for model in models:
        errors=[abs(row['gaps_ev'][model]-row['reference_ev']) for row in r['rows']]
        assert abs(sum(errors)/3-r['MAE_ev'][model])<1e-12
    lines=[r'\begin{tabular}{llrrrr}',r'\toprule',r'Molecule & State & Ref. & tPBE0 & All 20\% & Our 20/30\\',r'\midrule']
    labels={'1Sigma_u-':r'$^1\Sigma_u^-$','1Pi_g':r'$^1\Pi_g$','1A2_n_pi*':r'$^1A_2$ ($n\to\pi^*$)'}
    with (data/'excitation_comparison.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['molecule','state','reference_eV']+models)
        for row in r['rows']:
            vals=[row['gaps_ev'][m] for m in models]
            writer.writerow([row['species'],row['state'],row['reference_ev']]+vals)
            lines.append(row['species']+' & '+labels[row['state']]+f" & {row['reference_ev']:.2f} & "+' & '.join(f'{v:.3f}' for v in vals)+r'\\')
    lines.extend([r'\midrule',r'\multicolumn{3}{l}{Mean absolute error} & '+' & '.join(f"{r['MAE_ev'][m]:.3f}" for m in models)+r'\\',r'\bottomrule',r'\end{tabular}'])
    (out/'excitation_table.tex').write_text('\n'.join(lines)+'\n')
    # Source CASSCF/tPBE values from the archived published SI Table S5.
    source={'1Sigma_u-':(10.9,9.58),'1Pi_g':(11.8,8.64),'1A2_n_pi*':(4.2,3.93)}
    lines=[r'\begin{tabular}{lrrrr}',r'\toprule',r'State & CAS, SI & CAS, here & tPBE, SI & tPBE, here\\',r'\midrule']
    for row in r['rows']:
        cas,pbe=source[row['state']]
        lines.append(labels[row['state']]+f" & {cas:.2f} & {row['gaps_ev']['CASSCF']:.3f} & {pbe:.2f} & {row['gaps_ev']['tPBE']:.3f}"+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}']);(out/'reference_table.tex').write_text('\n'.join(lines)+'\n')
    c=audit['N2_atomization_correction_kcal_mol']
    validation=dict(status='PASS',qualified_molecular_states=5,transitions=3,energy_helper_archive_sha256=sha(helper),
                    molecular_result_sha256=sha(data/'result.json'),counting_audit_sha256=sha(out/'audit.json'),
                    N2_removed_PBE_atomization_kcal_mol=c['remove_PBE_ss']+c['remove_PBE_os'],
                    N2_added_MP2_atomization_kcal_mol=c['add_MP2_ss']+c['add_MP2_os'],
                    N2_net_atomization_change_kcal_mol=sum(c.values()))
    (out/'validation.json').write_text(json.dumps(validation,indent=2));print(json.dumps(validation,indent=2))


if __name__=='__main__':main()
