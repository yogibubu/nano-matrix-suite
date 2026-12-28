"""Validate common-coefficient occupation application and generate report data."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from fit_static_occupation_law import sha
from automatic_antiparallel import determine
from automatic_crossover import determine as crossover_determine
from natural_static_measure import fixtures


def read(p):return json.loads(p.read_text())


def table(path,columns,rows):
    lines=[r'\begin{tabular}{'+columns+'}',r'\toprule']
    for i,row in enumerate(rows):
        lines.append(' & '.join(row)+r'\\')
        if i==0:lines.append(r'\midrule')
    lines.extend([r'\bottomrule',r'\end{tabular}']);path.write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);args=p.parse_args()
    root=args.repository.resolve();docs=root/'docs/research/mr_pbe';out=docs/'static_occupation_model';code=root/'examples/indole_mcpdft'
    occ=read(out/'occupations.json');law=read(out/'common_law.json');rejected=read(out/'statewise_diagnostic_rejected.json');dh=read(out/'dh_enthalpy_fit.json');native=read(out/'native_validation.json')
    assert occ['request']['measure_sha256']==sha(code/'mr_benchmarks/natural_static_measure.py')
    assert occ['request']['driver_sha256']==sha(code/'mr_benchmarks/extract_mc_static_indices.py')
    assert law['request']['driver_sha256']==sha(code/'mr_benchmarks/fit_common_static_law.py')
    assert rejected['request']['driver_sha256']==sha(code/'mr_benchmarks/fit_static_occupation_law.py')
    assert law['request']['statewise_sha256']==sha(out/'statewise_diagnostic_rejected.json')
    assert law['request']['occupations_sha256']==sha(out/'occupations.json')
    assert dh['request']['driver_sha256']==sha(code/'monodeterminant_pilot/fit_dh_opposite_enthalpy.py')
    assert native['common_law_sha256']==sha(out/'common_law.json') and native['enthalpy_fit_sha256']==sha(out/'dh_enthalpy_fit.json')
    assert native['status']=='PASS' and native['max_error_hartree']<1e-8
    assert native['driver_sha256']==sha(code/'monodeterminant_pilot/verify_common_static_and_enthalpy.py')
    assert len(occ['states'])==31 and fixtures()['status']=='PASS'
    input_data=read(out/'indole_application_input.json');card=read(out/'calibration_card.json')
    expected=read(out/'indole_automatic_coefficient.json');actual=determine(input_data['states'],card)
    np.testing.assert_allclose(actual['CAS_antiparallel'],expected['CAS_antiparallel'],rtol=0,atol=1e-13)
    reversed_states=[dict(s,spin_natural_occupations=[list(reversed(n)) for n in s['spin_natural_occupations']]) for s in input_data['states'][::-1]]
    np.testing.assert_allclose(determine(reversed_states,card)['CAS_antiparallel'],actual['CAS_antiparallel'],rtol=0,atol=1e-13)
    primary=next(f for f in law['fits'] if f['kind']=='bounded_law')
    np.testing.assert_allclose(actual['CAS_antiparallel'],primary['indole_excluded_from_fit']['common_coefficient'],rtol=0,atol=1e-13)
    anchored=read(out/'indole_anchored_law.json')
    assert anchored['request']['driver_sha256']==sha(code/'mr_benchmarks/fit_indole_anchored_static_law.py')
    for filename,digest in anchored['request']['source_sha256'].items():
        assert sha(out/filename)==digest
    assert not anchored['request']['double_hybrid_data_used']
    anchored_card=dict(card,b_at_q0=anchored['b_at_q0'],b_at_q1=anchored['b_at_q1'],
                       status='Indole-constrained experimental calibration; poor benchmark transfer',
                       source_common_law_sha256=None,source_anchored_law_sha256=sha(out/'indole_anchored_law.json'))
    anchored_value=determine(input_data['states'],anchored_card)
    np.testing.assert_allclose(anchored_value['CAS_antiparallel'],.30,rtol=0,atol=1e-13)
    (out/'indole_anchored_calibration_card.json').write_text(json.dumps(anchored_card,indent=2)+'\n')
    (out/'indole_anchored_automatic_coefficient.json').write_text(json.dumps(anchored_value,indent=2)+'\n')
    crossover=read(out/'occupation_crossover.json')
    assert crossover['request']['driver_sha256']==sha(code/'mr_benchmarks/fit_occupation_crossover.py')
    for filename,digest in crossover['request']['source_sha256'].items():
        assert sha(out/filename)==digest
    assert not crossover['request']['double_hybrid_data_used']
    chosen=read(out/'occupation_power6.json')
    assert chosen['request']['driver_sha256']==sha(code/'mr_benchmarks/evaluate_mc_power6.py')
    assert chosen['request']['source_sha256']==sha(out/'occupation_crossover.json')
    assert chosen['request']['rows_sha256']==sha(out/'statewise_diagnostic_rejected.json')
    assert chosen['power']==6 and not chosen['request']['power_fitting']
    crossover_card=dict(schema='experimental.common-state-antiparallel-crossover.v1',law='saturating_power_20_30',descriptor='I_ND',
                        Dstar=chosen['Dstar'],power=chosen['power'],measure_DOI='10.1039/C6CP03072F',
                        status='Exponent fixed at 6 by user; indole used as 30% calibration anchor; independent validation pending',
                        source_sha256=sha(out/'occupation_power6.json'))
    (out/'crossover_calibration_card.json').write_text(json.dumps(crossover_card,indent=2)+'\n')
    applications={}
    for group in crossover['descriptors']['I_ND']:
        ensemble=[dict(name=key.rsplit('/',1)[1],weight=1.,spin_natural_occupations=s['descriptor']['spin_natural_occupations']) for key,s in occ['states'].items() if key.rsplit('/',1)[0]==group]
        applied=crossover_determine(ensemble,crossover_card)
        np.testing.assert_allclose(applied['CAS_antiparallel'],chosen['ensemble_coefficients'][group],rtol=0,atol=1e-13)
        reverse=[dict(s,spin_natural_occupations=[list(reversed(n)) for n in s['spin_natural_occupations'][::-1]]) for s in ensemble[::-1]]
        np.testing.assert_allclose(crossover_determine(reverse,crossover_card)['CAS_antiparallel'],applied['CAS_antiparallel'],rtol=0,atol=1e-13)
        applications[group]=applied
    (out/'crossover_automatic_applications.json').write_text(json.dumps(applications,indent=2)+'\n')
    # Determinant limit and a maximum two-orbital singlet are independent analytic fixtures.
    for occupations,expected_D in [([[1.,0.],[1.,0.]],0.),([[.5,.5],[.5,.5]],.5)]:
        value=crossover_determine([dict(name='fixture',weight=1.,spin_natural_occupations=occupations)],crossover_card)
        np.testing.assert_allclose(value['ensemble_mean_I_ND'],expected_D,rtol=0,atol=1e-14)
    np.testing.assert_allclose(applications['indole']['CAS_antiparallel'],.30,rtol=0,atol=1e-14)
    rows=[['System','CAS orbitals',r'$\overline{I}_{\rm ND}$',r'$b_\perp$ (\%)']]
    for atom in ['Be','C','Nplus','N','O']:
        g=['atomic/'+atom+'/'+str(n) for n in [4,8]]
        rows.append([atom.replace('Nplus',r'N$^+$'),'4 / 8',' / '.join(f"{applications[x]['ensemble_mean_I_ND']:.4f}" for x in g),' / '.join(f"{100*applications[x]['CAS_antiparallel']:.2f}" for x in g)])
    for label,group,n in [('N$_2$','molecular/N2',6),('H$_2$CO','molecular/H2CO',10),('Indole','indole',9)]:
        rows.append([label,str(n),f"{applications[group]['ensemble_mean_I_ND']:.4f}",f"{100*applications[group]['CAS_antiparallel']:.2f}"])
    table(out/'crossover_coefficients.tex','llrr',rows)
    rows=[['Descriptor','$p$','Train MAE','Train RMSE','Conditional CV RMSE']]
    for f in crossover['fits']:
        label={'I_ND':r'$I_{\rm ND}$','I_D':r'$I_{\rm D}$','I_T':r'$I_{\rm T}$','static_fraction':'$q$','entropy':'Entropy'}[f['descriptor']]
        rows.append([label,f"{f['power']:.3f}",f"{f['training_statistics']['MAE_ev']:.4f}",f"{f['training_statistics']['RMSE_ev']:.4f}",f"{f['conditional_leave_species_out_statistics']['RMSE_ev']:.4f}"])
    table(out/'crossover_diagnostics_table.tex','lrrrr',rows)
    dh50=read(out/'dh_x50_ss50_enthalpy.json');check50=read(out/'dh_x50_ss50_native_validation.json')
    assert dh50['request']['driver_sha256']==sha(code/'monodeterminant_pilot/fit_dh_x50_ss50_enthalpy.py')
    assert dh50['request']['helper_sha256']==sha(code/'monodeterminant_pilot/spin_pbe_scf.py')
    assert check50['driver_sha256']==sha(code/'monodeterminant_pilot/verify_dh_x50_ss50_enthalpy.py')
    assert check50['status']=='PASS' and check50['fit_sha256']==sha(out/'dh_x50_ss50_enthalpy.json')
    assert check50['max_error_hartree']<1e-8 and dh50['native_max_error_hartree']<1e-8
    assert dh50['request']['no_MC_training'] and len(dh50['rows'])==55
    r=np.array([v['response_DeltaHf'] for v in dh50['rows']]);y=np.array([v['target_DeltaHf']-v['baseline_DeltaHf'] for v in dh50['rows']])
    b=dh50['fits'][0]['MP2_antiparallel'];np.testing.assert_allclose(r@(r*b-y),0,rtol=0,atol=1e-7)
    rows=[['DH rule','HF / MP2 SS',r'MP2 OS','MAE','RMSE']]
    for f in dh50['fits']:
        if f['label']=='bounded':continue
        label={'free':'Fitted OS','OS30_control':'OS30 control','OS50_control':'OS50 control'}[f['label']]
        rows.append([label,'0.50 / 0.50',f"{f['MP2_antiparallel']:.6f}",f"{f['statistics']['MAE_kcal_mol']:.3f}",f"{f['statistics']['RMSE_kcal_mol']:.3f}"])
    table(out/'dh50_table.tex','llrrr',rows)
    joint=read(out/'dh_equal_exchange_parallel.json');joint_check=read(out/'dh_equal_exchange_parallel_native.json')
    assert joint['request']['driver_sha256']==sha(code/'monodeterminant_pilot/fit_dh_equal_exchange_parallel.py')
    assert joint['request']['fixed50_sha256']==sha(out/'dh_x50_ss50_enthalpy.json')
    assert joint_check['driver_sha256']==sha(code/'monodeterminant_pilot/verify_dh_equal_exchange_parallel.py')
    assert joint_check['status']=='PASS' and joint_check['fit_sha256']==sha(out/'dh_equal_exchange_parallel.json')
    assert joint_check['max_error_hartree']<1e-8 and joint['native_max_error_hartree']<1e-8
    rows=[['DH rule',r'$a_x=a_\parallel$',r'$b_\perp$','MAE','RMSE','LOO RMSE']]
    for label,f in [(r'Fixed 50\%',dh50['fits'][0]),('Optimized common $a$',joint['fits'][0])]:
        rows.append([label,f"{f['HF_exchange']:.6f}",f"{f['MP2_antiparallel']:.6f}",f"{f['statistics']['MAE_kcal_mol']:.3f}",f"{f['statistics']['RMSE_kcal_mol']:.3f}",f"{f['leave_one_out_statistics']['RMSE_kcal_mol']:.3f}"])
    table(out/'dh_joint_table.tex','lrrrrr',rows)
    zero=read(out/'dh_zero_opposite.json');selected33=read(out/'dh_33_zero_opposite.json')
    for result,script in [(zero,'fit_dh_zero_opposite.py'),(selected33,'evaluate_dh_33_zero_opposite.py')]:
        assert result['status']=='PASS' and result['native_max_error_hartree']<1e-8
        assert result['request']['driver_sha256']==sha(code/'monodeterminant_pilot'/script)
        assert result['request']['joint_sha256']==sha(out/'dh_equal_exchange_parallel.json')
        assert result['request']['no_MC_training']
    assert selected33['request']['HF_exchange']==selected33['request']['MP2_parallel']==.33
    assert selected33['request']['MP2_antiparallel']==0 and selected33['request']['PBE_antiparallel']==1
    assert selected33['request']['statistics_helper_sha256']==sha(code/'monodeterminant_pilot/fit_dh_zero_opposite.py')
    rows=[['DH rule',r'$a_x=a_\parallel$',r'$b_\perp$','MAE','RMSE']]
    for label,a,b,s in [('50 / fitted OS',.5,dh50['fits'][0]['MP2_antiparallel'],dh50['fits'][0]['statistics']),
                         ('Both optimized',joint['fits'][0]['HF_exchange'],joint['fits'][0]['MP2_antiparallel'],joint['fits'][0]['statistics']),
                         ('50 / zero OS',.5,0,zero['fits'][0]['statistics']),
                         ('Refit / zero OS',zero['fits'][1]['HF_exchange'],0,zero['fits'][1]['statistics']),
                         ('Selected 33 / zero OS',.33,0,selected33['statistics'])]:
        rows.append([label,f'{a:.6f}',f'{b:.6f}',f"{s['MAE_kcal_mol']:.3f}",f"{s['RMSE_kcal_mol']:.3f}"])
    table(out/'dh_selected_table.tex','lrrrr',rows)
    new_orbitals=read(out/'dh_33_fullC_orbitals.json');new_checks=read(out/'dh_33_fullC_orbitals_checks.json')
    assert new_orbitals['status']==new_checks['status']=='PASS' and len(new_orbitals['rows'])==55
    assert new_orbitals['request']['driver_sha256']==sha(code/'monodeterminant_pilot/run_dh_33_selfconsistent_orbitals.py')
    assert new_checks['driver_sha256']==sha(code/'monodeterminant_pilot/verify_dh_33_orbitals.py')
    assert new_checks['source_sha256']==sha(out/'dh_33_fullC_orbitals.json')
    assert new_orbitals['request']['frozen33_sha256']==sha(out/'dh_33_zero_opposite.json')
    assert new_orbitals['request']['orbital_optimization']
    assert not new_orbitals['missing_molecules'] and not new_orbitals['failed_scf']
    orbs20=read(out/'dh_33_on20_orbitals.json')
    assert orbs20['status']=='PASS' and len(orbs20['rows'])==55 and orbs20['native_max_error_hartree']<1e-8
    assert orbs20['request']['driver_sha256']==sha(code/'monodeterminant_pilot/evaluate_dh_33_on20_orbitals.py')
    assert orbs20['request']['HF_exchange']==.33 and orbs20['request']['generating_HF_exchange']==.2
    rows=[['Generating orbitals','Final energy','MAE','RMSE']]
    for orbitals,label,s in [(r'20\% HF / full PBEc','DH33/0',orbs20['statistics']),
                             (r'50\% HF / 87.5\% PBEc','DH33/0',selected33['statistics']),
                             (r'33\% HF / full PBEc','DH33/0',new_orbitals['statistics']),
                             (r'33\% HF / full PBEc','Parent hybrid',new_orbitals['parent_hybrid_statistics'])]:
        rows.append([orbitals,label,f"{s['MAE_kcal_mol']:.3f}",f"{s['RMSE_kcal_mol']:.3f}"])
    table(out/'dh_orbital_comparison.tex','llrr',rows)
    rows=[['Mixing rule','Train MAE','Train RMSE','Grouped CV MAE','Grouped CV RMSE']]
    for f in law['fits'][:2]:
        tr=f['training_statistics'];cv=f['leave_species_out_statistics']
        rows.append(['Constant' if f['kind']=='constant' else 'Occupation law',f"{tr['MAE_ev']:.4f}",f"{tr['RMSE_ev']:.4f}",f"{cv['MAE_ev']:.4f}",f"{cv['RMSE_ev']:.4f}"])
    tr=anchored['training_statistics'];cv=anchored['leave_species_out_statistics_conditional_on_indole_anchor']
    rows.append(['Indole-constrained',f"{tr['MAE_ev']:.4f}",f"{tr['RMSE_ev']:.4f}",f"{cv['MAE_ev']:.4f}",f"{cv['RMSE_ev']:.4f}"])
    table(out/'benchmark_table.tex','lrrrr',rows)
    rows=[['Rule',r'Common $b_\perp$','$L_b$','$L_a$','Gap']]
    for f in law['fits'][:2]:
        d=f['indole_excluded_from_fit'];rows.append(['Constant' if f['kind']=='constant' else 'Occupation law',f"{d['common_coefficient']:.6f}",f"{d['Lb_ev']:.4f}",f"{d['La_ev']:.4f}",f"{d['gap_ev']:.4f}"])
    old=read(docs/'spin_20_30_jun/result.json');v=old['selected_point'];rows.append(['Prior indole 20/30','0.300000',f"{v['Lb_ev']:.4f}",f"{v['La_ev']:.4f}",f"{v['gap_ev']:.4f}"])
    v=anchored['indole_calibration_anchor']
    np.testing.assert_allclose([v[k] for k in ['Lb_ev','La_ev','gap_ev']],[old['selected_point'][k] for k in ['Lb_ev','La_ev','gap_ev']],rtol=0,atol=1e-8)
    rows.append(['Indole-constrained','0.300000',f"{v['Lb_ev']:.4f}",f"{v['La_ev']:.4f}",f"{v['gap_ev']:.4f}"])
    t=old['request']['targets'];rows.append(['DFT/MRCI','---',f"{t['Lb_ev']:.4f}",f"{t['La_ev']:.4f}",f"{t['La_ev']-t['Lb_ev']:.4f}"])
    table(out/'indole_table.tex','lrrrr',rows)
    rows=[['DH fit',r'OS MP2 $b_\perp$','MAE','RMSE']]
    for f in dh['fits']:
        label={'unrestricted':'Free','convex_zero_one':r'$0\leq b_\perp\leq1$','prior_20_30':'Prior 20/30'}[f['label']]
        rows.append([label,f"{f['MP2_antiparallel']:.6f}",f"{f['MAE_kcal_mol']:.3f}",f"{f['RMSE_kcal_mol']:.3f}"])
    table(out/'enthalpy_table.tex','lrrr',rows)
    with (out/'occupations.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['state','ncas','nelectrons','I_ND','I_D','q'])
        for name,s in occ['states'].items():
            d=s['descriptor'];writer.writerow([name,s['ncas'],s['nelectrons'],d['I_ND'],d['I_D'],d['static_fraction']])
    diagnostics=[]
    for group in sorted({r['lower'].rsplit('/',1)[0] for r in rejected['rows']}):
        selected=[r for r in rejected['rows'] if r['lower'].rsplit('/',1)[0]==group]
        a=np.array([sum(r['response_ev']) for r in selected]);y=np.array([r['target_ev']-r['baseline_bos0_ev'] for r in selected]);b=float(a@y/(a@a))
        diagnostics.append(dict(ensemble=group,mean_q=law['ensemble_descriptors'][group],reference_optimized_b_diagnostic_only=b))
    (out/'individual_reference_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    validation=dict(status='PASS',states_with_valid_spin_occupations=31,target_free_application_replay=True,occupation_and_state_order_invariance=True,
                    model_is_common_coefficient=True,indole_anchor_replayed=True,MC_calibration_excludes_DH=True,crossover_replayed_all_ensembles=True,
                    DH50_normal_equation_pass=True,DH50_native_pass=True,DH_joint_native_pass=True,DH33_native_pass=True,DH33_new_orbitals_pass=True,DH33_on20_orbitals_pass=True,native_max_error_hartree=native['max_error_hartree'],
                    source_sha256={p.name:sha(p) for p in [out/'occupations.json',out/'common_law.json',out/'dh_enthalpy_fit.json',out/'calibration_card.json',out/'indole_anchored_law.json',out/'occupation_crossover.json',out/'occupation_power6.json',out/'dh_x50_ss50_enthalpy.json',out/'dh_equal_exchange_parallel.json',out/'dh_zero_opposite.json',out/'dh_33_zero_opposite.json',out/'dh_33_fullC_orbitals.json',out/'dh_33_on20_orbitals.json']})
    (out/'validation.json').write_text(json.dumps(validation,indent=2));print(json.dumps(validation,indent=2))


if __name__=='__main__':main()
