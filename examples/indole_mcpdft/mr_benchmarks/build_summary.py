"""Read-only validation and tables for held-out atoms and indole OS=0.64."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);args=p.parse_args()
    root=args.repository.resolve();docs=root/'docs/research/mr_pbe';code=root/'examples/indole_mcpdft'
    folder=docs/'mr_benchmarks';atomic=folder/'atomic_sfaee6'
    r=json.loads((atomic/'result.json').read_text());indole=json.loads((docs/'spin_os64_jun/result.json').read_text())
    assert r['request']['driver_sha256']==sha(code/'mr_benchmarks/run_atomic_sfaee.py')
    assert r['request']['spin_helper_sha256']==sha(code/'spin_channels_and_published_pbe.py')
    assert indole['request']['driver_sha256']==sha(code/'validate_spin_os64.py')
    assert indole['max_native_recombination_error_hartree']<1e-8
    initial=json.loads((atomic/'initial_request.json').read_text())
    assert initial['driver_sha256']==sha(atomic/'executed_initial_run_atomic_sfaee.py')
    assert r['host']==indole['host']=='Mac-2.homenet.telecomitalia.it'
    common=r['statistics_common_atoms'];assert len(common)==5
    checked=0;worst=0.
    for path in atomic.glob('*/*/*/result.json'):
        d=json.loads(path.read_text());e=d['energies_hartree']
        assert d['converged']
        assert abs(d['spin_square']-d['spin_2Ms']*(d['spin_2Ms']+2)/4)<1e-7
        assert abs(sum(d['natural_occupations'])-sum(d['nelecas']))<1e-7
        assert abs(e['tPBE0']-.25*e['CASSCF']-.75*e['tPBE'])<1e-8
        assert abs(e['ours20_30']-e['average20']-.1*(d['Kos']-d['Cos']))<1e-8
        worst=max(worst,d['native_correlation_recombination_error_hartree']);checked+=1
    assert checked==23 and worst<1e-8
    reweighted=json.loads((atomic/'reweighted20_36.json').read_text())
    assert reweighted['request']['driver_sha256']==sha(code/'mr_benchmarks/reweight_20_36.py')
    for row in r['rows']:
        new=next(x for x in reweighted['rows'] if x['atom']==row['atom'] and x['ncas']==row['ncas'])
        row['gaps_ev']['ours20_36']=new['gap_ev'];row['errors_ev']['ours20_36']=new['error_ev']
    for n in [4,8]:r['MAE_ev'][str(n)]['ours20_36']=reweighted['MAE_ev'][str(n)]
    models=['tPBE','tPBE0','average20','ours20_30','ours20_36']
    table=[r'\begin{tabular}{lrrrrr}',r'\toprule',r'Active orbitals & tPBE & tPBE0 & Average 20\% & Our 20/30 & Our 20/36\\',r'\midrule']
    for n in [4,8]:
        for model in models:
            expected=sum(abs(row['errors_ev'][model]) for row in r['rows'] if row['ncas']==n and row['atom'] in common)/5
            assert abs(expected-r['MAE_ev'][str(n)][model])<1e-10
        table.append(str(n)+' & '+' & '.join(f"{r['MAE_ev'][str(n)][m]:.3f}" for m in models)+r'\\')
    table.extend([r'\bottomrule',r'\end{tabular}'])
    (folder/'atomic_mae_table.tex').write_text('\n'.join(table)+'\n')
    with (folder/'atomic_gaps.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['atom','active_electrons','active_orbitals','reference_eV']+models)
        for row in r['rows']:writer.writerow([row['atom'],row['nelecas'],row['ncas'],row['reference_ev']]+[row['gaps_ev'][m] for m in models])
    detailed=[r'\begin{tabular}{lrrrrrr}',r'\toprule',r'Atom & $N_{\rm act}$ & Ref. & tPBE0 & Our 20/30 & Our 20/36 & 20/36 error\\',r'\midrule']
    for row in r['rows']:
        label=row['atom'].replace('plus',r'$^+$')
        detailed.append(label+f" & {row['ncas']} & {row['reference_ev']:.2f} & {row['gaps_ev']['tPBE0']:.3f} & {row['gaps_ev']['ours20_30']:.3f} & {row['gaps_ev']['ours20_36']:.3f} & {row['errors_ev']['ours20_36']:+.3f}"+r'\\')
    detailed.extend([r'\bottomrule',r'\end{tabular}'])
    (folder/'atomic_gaps_table.tex').write_text('\n'.join(detailed)+'\n')
    tab=[r'\begin{tabular}{lrrrr}',r'\toprule',r'On-top OS & $L_b$ & $L_a$ & $L_a-L_b$ & RMS error\\',r'\midrule']
    for row in indole['rows']:
        tab.append(row['label'].split('_')[-1]+f" & {row['Lb_ev']:.6f} & {row['La_ev']:.6f} & {row['gap_ev']:.6f} & {row['RMS_ev']:.6f}"+r'\\')
    target=indole['reference']
    tab.append(f"DFT/MRCI & {target['Lb_ev']:.6f} & {target['La_ev']:.6f} & {target['La_ev']-target['Lb_ev']:.6f} & ---"+r'\\')
    tab.extend([r'\bottomrule',r'\end{tabular}'])
    (folder/'indole_table.tex').write_text('\n'.join(tab)+'\n')
    (folder/'validation.json').write_text(json.dumps(dict(status='PASS',checked_atomic_states=checked,common_gap_cases=5,
        atomic_native_correlation_error_max_hartree=worst,indole_native_recombination_error_hartree=indole['max_native_recombination_error_hartree'],
        atomic_result_sha256=sha(atomic/'result.json'),indole_result_sha256=sha(docs/'spin_os64_jun/result.json')),indent=2))
    print('PASS: 23 converged atomic states, 5 common gaps, all formula and provenance checks; indole independent native check.')


if __name__=='__main__':main()
