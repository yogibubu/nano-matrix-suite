"""Read-only validation and tables for approved DH20/30 and MC30/30 controls."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):return json.loads(path.read_text())


def table(path,columns,rows):
    lines=[r'\begin{tabular}{'+columns+'}',r'\toprule']
    for i,row in enumerate(rows):
        lines.append(' & '.join(row)+r'\\')
        if i==0:lines.append(r'\midrule')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    path.write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);args=p.parse_args()
    root=args.repository.resolve();docs=root/'docs/research/mr_pbe';out=docs/'weight_controls_20261223'
    request=read(out/'request.json')
    code=root/'examples/indole_mcpdft/monodeterminant_pilot'
    assert request['driver_sha256']==sha(code/'compare_dh_and_mc_weights.py')
    assert request['callback_sha256']==sha(code/'spin_pbe_scf.py')
    assert request['exchange']==.2 and not request['orbital_optimization'] and not request['parameter_fitting']
    assert request['host']=='Mac-2.homenet.telecomitalia.it'
    dh=read(out/'dh20_30.json');atom=read(out/'mc30_30_atoms.json');indole=read(out/'mc30_30_indole.json')
    for r in [dh,atom,indole]:assert r['request']==request
    prior_dh=read(docs/'dh_20_36_3f12/result.json')
    prior_atoms=read(docs/'mr_benchmarks/atomic_sfaee6/result.json')
    assert request['source_dh_sha256']==sha(docs/'dh_20_36_3f12/result.json')
    assert request['source_atomic_sha256']==sha(docs/'mr_benchmarks/atomic_sfaee6/result.json')
    assert len(dh['rows'])==55 and len(dh['energies_hartree'])==67
    assert len(atom['points'])==23 and len(atom['rows'])==11 and len(atom['statistics_common_atoms'])==5
    assert dh['max_native_error_hartree']<1e-8 and indole['max_native_error_hartree']<1e-8
    assert max(r['error_hartree'] for r in atom['native_checks'])<1e-8
    for name,value in dh['energies_hartree'].items():
        d=prior_dh['points'][name]
        expected=d['PBE20_energy_hartree']+.2*(d['MP2_ss']-d['PBE_ss'])+.3*(d['MP2_os']-d['PBE_os'])
        assert abs(value-expected)<1e-10
    for key,point in atom['points'].items():
        source=docs/'mr_benchmarks/atomic_sfaee6'/key/'result.json';d=read(source)
        assert point['source_sha256']==sha(source)
        assert abs(point['energy_hartree']-d['energies_hartree']['ours20_30']-.1*(d['Kss']-d['Css']))<1e-10
    for n in [4,8]:
        errors=[abs(r['error_ev']) for r in atom['rows'] if r['ncas']==n and r['atom'] in atom['statistics_common_atoms']]
        assert abs(sum(errors)/5-atom['statistics_ev'][str(n)]['MAE'])<1e-12
    # Reuse the already computed native average-hybrid 20% control.
    retained20=read(docs/'spin_20_30_jun/result.json')
    controls25=read(docs/'spin_controls_jun/result.json')
    channels=read(docs/'independent_spin_scaling_jun/result.json')
    e20=retained20['native_average_energies_hartree']
    for i,(energy,base) in enumerate(zip(e20,retained20['selected_point']['energies_hartree'])):
        kos=controls25['spin_interaction_diagnostics'][i]['opposite_spin_cumulant_interaction_hartree']
        cos=channels['on_top_channels'][i]['PBE_antiparallel']
        assert abs(energy-(base-.1*(kos-cos)))<1e-10
    for path in (docs/'mr_benchmarks/atomic_sfaee6').glob('*/*/*/result.json'):
        point=read(path);e=point['energies_hartree']
        assert abs(e['average20']-.2*e['CASSCF']-.8*e['tPBE'])<1e-8
    ev=27.211386245981
    describe20=dict(Lb_ev=(e20[1]-e20[0])*ev,La_ev=(e20[2]-e20[0])*ev,gap_ev=(e20[2]-e20[1])*ev)
    record20=dict(exchange=.2,CAS_parallel=.2,CAS_antiparallel=.2,on_top_exchange=.8,on_top_parallel=.8,on_top_antiparallel=.8,
                  evaluation='Retained independently evaluated native average-hybrid control; no new wavefunction calculation',
                  indole=describe20,energies_hartree=e20,reference_wavefunction_sha256=retained20['request']['reference_sha256'],
                  source_sha256={str(path.relative_to(docs)):sha(path) for path in [docs/'spin_20_30_jun/result.json',docs/'spin_controls_jun/result.json',docs/'mr_benchmarks/atomic_sfaee6/result.json']},
                  atomic_MAE_ev={str(n):prior_atoms['MAE_ev'][str(n)]['average20'] for n in [4,8]})
    (out/'mc20_all.json').write_text(json.dumps(record20,indent=2))
    standard=read(docs/'standard_pbe0_dh_control/result.json')
    standard_checks=read(docs/'standard_pbe0_dh_control/independent_checks.json')
    assert standard['request']['driver_sha256']==sha(code/'check_standard_pbe0_dh.py')
    assert standard_checks['status']=='PASS' and len(standard['rows'])==55
    for point in standard['points'].values():
        assert point['converged'] and point['fock_commutator_norm']<1e-4
        assert abs(point['energy_hartree']-point['SCF_energy_hartree']-.125*(point['MP2_ss']+point['MP2_os']))<1e-10

    rows=[['Model','MAE','RMSE','Bias']]
    for label,metric in [(r'Hybrid 20\%, full PBE correlation',None),('DH 20/36',prior_dh['statistics']),('DH 20/30',None)]:
        if label.startswith('Hybrid'):
            vals=[r['PBE20_error_kcal_mol'] for r in dh['rows']]
            mae=sum(map(abs,vals))/55;rmse=(sum(v*v for v in vals)/55)**.5;bias=sum(vals)/55
        elif label=='DH 20/36':mae,rmse,bias=metric['MAE_kcal_mol'],metric['RMSE_kcal_mol'],metric['bias_kcal_mol']
        else:
            metric=dh['statistics_kcal_mol'];mae,rmse,bias=metric['MAE'],metric['RMSE'],metric['bias']
        rows.append([label,f'{mae:.3f}',f'{rmse:.3f}',f'{bias:+.3f}'])
    metric=standard['statistics']
    rows.append(['Standard PBE0-DH',f"{metric['MAE_kcal_mol']:.3f}",f"{metric['RMSE_kcal_mol']:.3f}",f"{metric['bias_kcal_mol']:+.3f}"])
    table(out/'dh_table.tex','lrrr',rows)
    rows=[['Active orbitals','tPBE0','MC all 20','MC 20/30','MC 30/30']]
    for n in [4,8]:rows.append([str(n),f"{prior_atoms['MAE_ev'][str(n)]['tPBE0']:.3f}",f"{prior_atoms['MAE_ev'][str(n)]['average20']:.3f}",f"{prior_atoms['MAE_ev'][str(n)]['ours20_30']:.3f}",f"{atom['statistics_ev'][str(n)]['MAE']:.3f}"])
    table(out/'atomic_table.tex','lrrrr',rows)
    rows=[['CAS correlation weights','$L_b$','$L_a$','$L_a-L_b$','RMS error']]
    for key,label in [('baseline20_30','20/30'),('MC30_30','30/30')]:
        d=indole[key];rows.append([label]+[f'{d[k]:.6f}' for k in ['Lb_ev','La_ev','gap_ev','RMS_ev']])
    ref=indole['reference'];rows.append(['DFT/MRCI',f"{ref['Lb_ev']:.6f}",f"{ref['La_ev']:.6f}",f"{ref['La_ev']-ref['Lb_ev']:.6f}",'---'])
    rows.insert(1,['20/20/20']+[f'{describe20[k]:.6f}' for k in ['Lb_ev','La_ev','gap_ev']]+['---'])
    p25=next(x for x in controls25['published_hybrid_controls'] if x['hybrid_type']=='average')
    rows.insert(1,['25/25/25 (tPBE0)']+[f'{p25[k]:.6f}' for k in ['Lb_ev','La_ev','gap_ev']]+['---'])
    rows[0][0]=r'Model $(a_x/b_\parallel/b_\perp)$'
    for row in rows:
        if row[0]=='20/30':row[0]='20/20/30'
        elif row[0]=='30/30':row[0]='20/30/30'
    table(out/'indole_table.tex','lrrr',[row[:4] for row in rows])
    with (out/'dh_comparison.csv').open('w',newline='') as stream:
        fields=['molecule','reference_atomization_kcal_mol','atomization_kcal_mol','error_kcal_mol','DH20_36_error_kcal_mol','PBE20_error_kcal_mol']
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(dh['rows'])
    with (out/'atomic_comparison.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['atom','active_orbitals','reference_eV','MC20_30_eV','MC30_30_eV'])
        for row in atom['rows']:
            old=next(r for r in prior_atoms['rows'] if r['atom']==row['atom'] and r['ncas']==row['ncas'])
            writer.writerow([row['atom'],row['ncas'],row['reference_ev'],old['gaps_ev']['ours20_30'],row['gap_ev']])
    validation=dict(status='PASS',qualified_DH_species=67,complete_DH_atomizations=55,qualified_atomic_states=23,common_atomic_gaps=5,
                    max_native_DH_error_hartree=dh['max_native_error_hartree'],max_native_MC_atomic_error_hartree=max(c['error_hartree'] for c in atom['native_checks']),
                    max_native_MC_indole_error_hartree=indole['max_native_error_hartree'],
                    standard_PBE0_DH_checks=standard_checks,source_hashes={p.name:sha(p) for p in [out/'dh20_30.json',out/'mc30_30_atoms.json',out/'mc30_30_indole.json',out/'mc20_all.json']})
    (out/'validation.json').write_text(json.dumps(validation,indent=2));print(json.dumps(validation,indent=2))


if __name__=='__main__':main()
