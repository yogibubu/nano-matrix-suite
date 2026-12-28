"""Assemble the final PBE-family tables from verified numerical records."""
import csv
import hashlib
import json
from pathlib import Path


def main():
 root=Path(__file__).resolve().parents[3];out=root/'docs/research/mr_pbe/reference_spectral_benchmark'
 load=lambda p:json.loads(p.read_text());digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 result=load(out/'molecular_validation.json');assert result['status']=='PASS' and len(result['rows'])==9 and len(result['cases'])==8
 assert all(r['lower'].startswith('molecular/') for r in result['rows'])
 owner=root/'examples/indole_mcpdft/mr_benchmarks/verify_pi_virtual_benchmark.py';assert digest(owner)==result['request']['driver_sha256']
 hybrid=root/'docs/research/mr_pbe/g2_1_3f12_extended/result.json';assert digest(hybrid)==result['request']['hybrid_source_sha256']
 dhpath=root/'docs/research/mr_pbe/static_occupation_model/dh_33_fullC_orbitals.json';dh=load(dhpath);dhcheck=load(dhpath.with_name('dh_33_fullC_orbitals_checks.json'))
 assert dh['status']==dhcheck['status']=='PASS' and digest(dhpath)==dhcheck['source_sha256']
 standardpath=root/'docs/research/mr_pbe/standard_pbe0_dh_control/result.json';standard=load(standardpath)
 adopted=load(out/'adopted_indole.json');assert adopted['status']=='PASS'
 pyr=load(out/'pyridine_cas87.json');checked=load(out/'pyridine_cas87_verification.json');hole=load(out/'pyridine_hole_response.json')
 assert pyr['status']==checked['status']==hole['status']=='PASS'
 assert pyr['export_provenance']['executed_record_sha256']==checked['request']['source_sha256']
 assert pyr['wavefunction_sha256']==checked['request']['wavefunction_sha256']
 assert digest(root/'examples/indole_mcpdft/mr_benchmarks/verify_pyridine_cas87.py')==checked['request']['driver_sha256']
 def write_csv(name,fields,rows):
  with (out/name).open('w',newline='') as stream:
   w=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
 def table(name,columns,header,rows):
  lines=[r'\begin{tabular}{'+columns+'}',r'\toprule',header+r'\\',r'\midrule']
  lines+=[' & '.join(row)+r'\\' for row in rows];lines+=[r'\bottomrule',r'\end{tabular}'];(out/name).write_text('\n'.join(lines)+'\n')
 names={'H2CO':'Formaldehyde','N2':r'N$_2$','pyrazine':'Pyrazine','pyridazne':'Pyridazine','pyrimidine':'Pyrimidine','acetaldehyde':'Acetaldehyde','acetone':'Acetone','napthalene':'Naphthalene'}
 fields=['id','weight','reference_ev','tPBE0_ev','model_ev','tPBE0_error_ev','model_error_ev'];write_csv('mc_transitions.csv',fields,[{k:r[k] for k in fields} for r in result['rows']])
 cases=[]
 for key,r in result['cases'].items():
  cases.append(dict(system=key,CAS_electrons=r['CAS'][0],CAS_orbitals=r['CAS'][1],roots=len(r['states']),D=r['descriptor'],chi=r['coefficients']['chi'],common_b=r['coefficients']['CAS_antiparallel']))
 write_csv('common_coefficients.csv',list(cases[0]),cases)
 table('coefficients.tex','lrrrr',r'System / CAS & States & $D$ & $\chi$ & $b$',[
  [names[r['system'].split('/')[1]]+f" ({r['CAS_electrons']},{r['CAS_orbitals']})",str(r['roots']),f'{r["D"]:.6f}',f'{r["chi"]:.6f}',f'{r["common_b"]:.6f}'] for r in cases])
 labels={'H2CO_1A2_n_pi*':'Formaldehyde','N2_1Sigma_u-':r'N$_2$ $^1\Sigma_u^-$','N2_1Pi_g':r'N$_2$ $^1\Pi_g$'}
 table('mc_individual.tex','lrrrrr',r'System/state & Reference & t-PBE0 & Model & $\epsilon_{\mathrm{tPBE0}}$ & $\epsilon_{\mathrm{model}}$',[
  [labels.get(r['id'],names.get(r['id'],r['id']))]+[f'{r[k]:.4f}' for k in ['reference_ev','tPBE0_ev','model_ev','tPBE0_error_ev','model_error_ev']] for r in result['rows']])
 stat=result['statistics']['molecules'];table('mc_mae.tex','lrr',r'Set & t-PBE0 & Present model',[
  ['Molecular excitations',f'{stat["tPBE0_ev"]["MAE_ev"]:.3f}',f'{stat["model_ev"]["MAE_ev"]:.3f}']])
 hs=result['hybrid_DeltaHf298']['statistics'];table('hybrid_mae.tex','lrr',r'Model & HF exchange & MAE / kcal mol$^{-1}$',[
  ['PBE0','0.25',f'{hs["PBE0"]["MAE_kcal_mol"]:.3f}'],['H20','0.20',f'{hs["PBE20_C100"]["MAE_kcal_mol"]:.3f}']])
 table('dh_mae.tex','lrrrr',r'Model & $a_x$ & $c_{\parallel}^{(2)}$ & $c_{\perp}^{(2)}$ & MAE',[
  ['PBE0-DH','0.50','0.125','0.125',f'{standard["statistics"]["MAE_kcal_mol"]:.3f}'],['D33','0.33','0.33','0',f'{dh["statistics"]["MAE_kcal_mol"]:.3f}']])
 hrows=[];family=[];dr={r['molecule']:r for r in dh['rows']};sr={r['molecule']:r for r in standard['rows']}
 for r in result['hybrid_DeltaHf298']['rows']:
  n=r['molecule'];row=dict(molecule=n,reference_DeltaHf298=r['reference_DeltaHf298_kcal_mol'])
  for key in ['PBE0','PBE20_C100']:row[key]=r[key]['DeltaHf298_kcal_mol'];row[key+'_error']=r[key]['error_kcal_mol']
  hrows.append(row);std_error=-sr[n]['error_kcal_mol']
  family.append(dict(molecule=n,reference_DeltaHf298=row['reference_DeltaHf298'],PBE0=row['PBE0'],PBE0_error=row['PBE0_error'],H20=row['PBE20_C100'],H20_error=row['PBE20_C100_error'],D33=dr[n]['DeltaHf'],D33_error=dr[n]['error_kcal_mol'],PBE0_DH=row['reference_DeltaHf298']+std_error,PBE0_DH_error=std_error))
 assert len(family)==55 and set(dr)==set(sr)=={r['molecule'] for r in hrows}
 write_csv('hybrid_enthalpies.csv',list(hrows[0]),hrows);write_csv('family_enthalpies.csv',list(family[0]),family)
 def enthalpy_table(filename,caption,label,keys,header):
  lines=[r'\begin{longtable}{lrrrrr}',r'\caption{'+caption+r'}\label{'+label+r'}\\',r'\toprule '+header+r'\\\midrule\endfirsthead',r'\toprule '+header+r'\\\midrule\endhead']
  for r in family:lines.append(' & '.join([r['molecule'].replace('_',r'\_')]+[f'{r[k]:.3f}' for k in keys])+r'\\')
  lines.append(r'\bottomrule\end{longtable}');(out/filename).write_text('\n'.join(lines)+'\n')
 enthalpy_table('hybrid_individual.tex','Hybrid formation enthalpies at 298 K and signed errors, kcal mol$^{-1}$.','tab:SI_hybrid',['reference_DeltaHf298','PBE0','H20','PBE0_error','H20_error'],r'Molecule & Reference & PBE0 & H20 & $\epsilon_{\mathrm{PBE0}}$ & $\epsilon_{\mathrm{H20}}$')
 enthalpy_table('additional_enthalpies.tex','Double-hybrid formation enthalpies at 298 K and signed errors, kcal mol$^{-1}$.','tab:SI_DH',['reference_DeltaHf298','PBE0_DH','D33','PBE0_DH_error','D33_error'],r'Molecule & Reference & PBE0-DH & D33 & $\epsilon_{\mathrm{PBE0-DH}}$ & $\epsilon_{\mathrm{D33}}$')
 comparison=[]
 for name in ['t-PBE0','Present model','DFT/MRCI']:
  r=adopted['indole'][name];comparison.append(dict(model='Reference calculation' if name=='DFT/MRCI' else name,Lb_ev=r['Lb_ev'],La_ev=r['La_ev'],gap_ev=r['La_ev']-r['Lb_ev']))
 write_csv('indole_comparison.csv',list(comparison[0]),comparison);table('indole.tex','lrrr',r'Model & $L_b$ & $L_a$ & $L_a-L_b$',[[r['model'],f'{r["Lb_ev"]:.4f}',f'{r["La_ev"]:.4f}',f'{r["gap_ev"]:.4f}'] for r in comparison])
 prows=[]
 for label,key in [('t-PBE0','tPBE0_ev'),('Present model','model_ev')]:
  first,second=(r[key] for r in pyr['rows']);prows.append(dict(model=label,n_pi_ev=first,pi_pi_ev=second,gap_ev=second-first))
 prows+=[dict(model='With hole response',n_pi_ev=hole['corrected_excitation_ev'][0],pi_pi_ev=hole['corrected_excitation_ev'][1],gap_ev=hole['separation_ev']),dict(model='Reference calculation',n_pi_ev=4.95,pi_pi_ev=5.14,gap_ev=.19)]
 write_csv('pyridine_comparison.csv',list(prows[0]),prows);table('pyridine.tex','lrrr',r'Model & $n\pi^*$ & $\pi\pi^*$ & Separation',[[r['model'],f'{r["n_pi_ev"]:.4f}',f'{r["pi_pi_ev"]:.4f}',f'{r["gap_ev"]:.4f}'] for r in prows])
 source=[owner,hybrid,dhpath,dhpath.with_name('dh_33_fullC_orbitals_checks.json'),standardpath,Path(__file__),out/'adopted_indole.json',out/'molecular_validation.json',out/'operator_closure.json',out/'pyridine_hole_response.json',out/'pyridine_number_operator.json',out/'pyridine_cas87.json',out/'pyridine_cas87_verification.json']
 source+=sorted((out/'pyridine_cas87_state_records').glob('*.json'))
 names=['common_coefficients.csv','mc_transitions.csv','hybrid_enthalpies.csv','family_enthalpies.csv','indole_comparison.csv','pyridine_comparison.csv','coefficients.tex','mc_individual.tex','mc_mae.tex','hybrid_mae.tex','dh_mae.tex','hybrid_individual.tex','additional_enthalpies.tex','indole.tex','pyridine.tex']
 source += [out/n for n in names]
 (out/'manifest.json').write_text(json.dumps({str(p.relative_to(root)):digest(p) for p in source},indent=2)+'\n')
 print('Final PBE-family tables and supporting numerical records: PASS')


if __name__=='__main__':main()
