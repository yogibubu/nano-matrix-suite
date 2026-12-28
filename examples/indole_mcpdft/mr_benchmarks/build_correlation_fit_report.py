"""Read-only validation, tables and CSV for fixed-exchange correlation fits."""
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
    lines.extend([r'\bottomrule',r'\end{tabular}']);path.write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);args=p.parse_args()
    root=args.repository.resolve();docs=root/'docs/research/mr_pbe';out=docs/'correlation_fit_x20';code=root/'examples/indole_mcpdft'
    mc=read(out/'mc_fit.json');dh=read(out/'dh_fit.json');native=read(out/'native_validation.json')
    assert mc['request']['driver_sha256']==sha(code/'mr_benchmarks/fit_benchmark_correlation.py')
    assert dh['request']['driver_sha256']==sha(code/'monodeterminant_pilot/fit_dh_correlation.py')
    assert native['driver_sha256']==sha(code/'monodeterminant_pilot/verify_fitted_correlation.py')
    assert native['mc_fit_sha256']==sha(out/'mc_fit.json') and native['dh_fit_sha256']==sha(out/'dh_fit.json')
    assert native['status']=='PASS' and native['max_error_hartree']<1e-8
    assert dh['request']['source_result_sha256']==sha(docs/'dh_20_36_3f12/result.json')
    assert dh['request']['source_scf_sha256']==sha(docs/'g2_1_3f12_extended/result.json')
    for src,h in mc['request']['source_sha256'].items():
        if src.startswith('atomic_sfaee6_qualified/'):path=docs/'mr_benchmarks/atomic_sfaee6'/src.split('atomic_sfaee6_qualified/',1)[1]
        elif src.startswith('molecular_excitation_pilot/'):path=docs/src
        elif '/spin_20_30_jun/' in src:path=docs/'spin_20_30_jun/result.json'
        elif '/spin_pbe_controls_jun/' in src:path=docs/'spin_controls_jun/result.json'
        elif '/independent_spin_scaling_jun/' in src:path=docs/'independent_spin_scaling_jun/result.json'
        else:raise ValueError(src)
        assert sha(path)==h,str(path)
    rows=[['Atomic orbitals','Free weights',r'$b_\parallel$ (\%)',r'$b_\perp$ (\%)','RMSE','MAE']]
    subsets=[['Scope','Atomic orbitals','Free weights',r'$b_\parallel$ (\%)',r'$b_\perp$ (\%)','RMSE']]
    csvrows=[]
    for n,profile in mc['profiles'].items():
        for f in profile['fits']:
            predicted=f['predictions'];error=[r['error_ev'] for r in predicted]
            assert abs(sum(e*e for e in error)/len(error)-f['statistics']['RMSE_ev']**2)<1e-12
            w=f['weights'];count=len(f['free_channels'])
            record=[n,str(count),f"{100*w['CAS_parallel']:.2f}",f"{100*w['CAS_antiparallel']:.2f}",f"{f['statistics']['RMSE_ev']:.4f}",f"{f['statistics']['MAE_ev']:.4f}"]
            if f['scope']=='pooled_8':rows.append(record)
            elif f['scope']!='molecular_3' or n=='4':subsets.append([f['scope'].replace('_',r'\_'),n if f['scope']=='atomic_5' else '---']+record[1:-1])
            for pred in predicted:csvrows.append(dict(profile=n,scope=f['scope'],free_weights=count,**pred))
        one=next(f for f in profile['fits'] if f['scope']=='pooled_8' and len(f['free_channels'])==1)
        two=next(f for f in profile['fits'] if f['scope']=='pooled_8' and len(f['free_channels'])==2)
        assert two['statistics']['RMSE_ev']<=one['statistics']['RMSE_ev']+1e-12
    table(out/'mc_table.tex','llrrrr',rows);table(out/'subset_table.tex','lllrrr',subsets)
    fields=['profile','scope','free_weights','id','species','reference_ev','fitted_ev','error_ev']
    with (out/'mc_predictions.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(csvrows)
    rows=[['DH model',r'MP2 $b_\parallel$ (\%)',r'MP2 $b_\perp$ (\%)','RMSE','MAE']]
    for f in dh['fits']:
        w=f['weights'];assert w['HF_exchange']==.2
        rows.append(['Free' if f['label']=='unrestricted' else r'$0\leq b_s\leq1$',f"{100*w['MP2_parallel']:.2f}",f"{100*w['MP2_antiparallel']:.2f}",f"{f['statistics']['RMSE_kcal_mol']:.3f}",f"{f['statistics']['MAE_kcal_mol']:.3f}"])
    table(out/'dh_table.tex','lrrrr',rows)
    with (out/'dh_predictions.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['fit','molecule','atomization_kcal_mol','error_kcal_mol'])
        for f in dh['fits']:
            for r in f['predictions']:writer.writerow([f['label'],r['molecule'],r['atomization_kcal_mol'],r['error_kcal_mol']])
    validation=dict(status='PASS',MC_profiles=2,MC_pooled_observations_per_profile=8,DH_observations=55,
                    source_hash_checks=True,nested_least_squares_checks=True,max_native_error_hartree=native['max_error_hartree'],
                    result_sha256={p.name:sha(p) for p in [out/'mc_fit.json',out/'dh_fit.json',out/'native_validation.json']})
    (out/'report_validation.json').write_text(json.dumps(validation,indent=2));print(json.dumps(validation,indent=2))


if __name__=='__main__':main()
