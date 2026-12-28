"""Report accepted-limit comparisons separately from soft-only diagnostics."""
from pathlib import Path
import os,json,csv
ROOT=Path(os.environ.get('FAM_CAMPAIGN_ROOT',Path(__file__).resolve().parent));OUT=ROOT/'full_geometry_refinement_fits'
tags=('domain180_restart','domain180_variable_bath','BO_refined_fixed','BO_refined_variable','domain180_soft_only_diagnostic','domain180_reprojected')
rows=[];loaded={}
for tag in tags:
 p=OUT/tag/'fixed_hyperfine';s=json.loads((p/'summary.json').read_text());r=json.loads((p/'result.json').read_text());loaded[tag]=(s,r)
 bond=max(abs(v['delta_from_NERD']) for v in s['geometry_parameters'] if v['kind']=='bond');angle=max(abs(v['delta_from_NERD']) for v in s['geometry_parameters'] if v['kind']=='angle');admissible=bond<=.002000001 and angle<=.3000001
 rows.append(dict(tag=tag,RMS_MHz=s['RMS_MHz'],parent_RMS_MHz=s['parent_RMS_MHz'],maximum_bond_deviation_A=bond,maximum_valence_angle_deviation_degree=angle,within_original_limits=admissible,success=s['success']))
valid=[v for v in rows if v['within_original_limits'] and v['success']];best=min(valid,key=lambda v:v['RMS_MHz']);s,r=loaded[best['tag']]
with (OUT/'further_comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
q=json.loads((ROOT/'analytic_BO_refinement/selected_residual.json').read_text());baseline=loaded['domain180_restart'][0]['RMS_MHz'];geo=[]
for v in s['geometry_parameters']:geo.append(dict(parameter=v['label'],unit=v['unit'],NERD=v['NERD'],SE_candidate=v['NH2_predicates'],delta_from_NERD=v['delta_from_NERD'],standard_uncertainty=None))
p=r['physical_parameterization']
for v,z in zip(p['predicates'],p['predicate_standardized_residuals']):
 if v['label_pattern'].startswith('U'):geo.append(dict(parameter=v['label_pattern'],unit='degree',NERD=v['value'],SE_candidate=v['value']+v['sigma']*z,delta_from_NERD=v['sigma']*z,standard_uncertainty=None))
with (OUT/'further_geometry_parameters.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(geo[0]));w.writeheader();w.writerows(geo)
lines=['FAM: ulteriore raffinamento, riferimento NERD','',
'PCS4: confronto richiesto e successivamente ritirato dall utente; nessuna struttura PCS4 sostitutiva inventata o usata. Tutti i predicates e gli scostamenti del presente confronto sono riferiti a NERD.','',
'Stessi 60 dati, tutti i cinque isotopologhi, stesse incertezze e parametri iperfini/quartici pubblicati. Dodici coordinate native ORACLE/SMITH ESALC-I libere. Fuori piano con predicates morbidi sigma 3 gradi; limiti su legami +/-2 mA e angoli di valenza +/-0.3 gradi. Numerica su Mac Studio; nessun nuovo QM.','',
'FUNZIONE ANALITICA BO:',
f"Aggiunto al modello esponenziale precedente un residuo gaussiano analitico Hermite, inversione pari, usando gli stessi {q['source_points']} punti e le loro derivate. Energia, gradiente e Hessiano del modello all origine preservati esattamente tramite condizionamento del kernel.",
f"Validazione escludendo insieme ogni coppia di punti legata dall inversione e tutte le rispettive derivate: il modello esponenziale viene rifittato in ogni esclusione. RMS di predizione a bassa energia (<2000 cm-1): {q['baseline_low_energy_CV_cm']:.6f} -> {q['full_refit_low_energy_CV_cm']:.6f} cm-1. RMS su tutte le energie escluse: {q['baseline_pair_CV_cm']:.6f} -> {q['full_refit_pair_CV_cm']:.6f} cm-1.",
'La funzione e stata selezionata dai dati QM esistenti, senza usare dati MW o IR. Il raffinamento del DVR usa solo la funzione analitica sul medesimo dominio numerico +/-1.8; il dominio acquisito originario resta +/-1.5. La coda esterna e quindi ancora un estrapolazione analitica dichiarata, non dati elettronici aggiuntivi.',
'Stessi tensori cinetici e campi del bagno. Hessiano attivo invariato e cubiche del potenziale pari nulle: il controtermine VPT2 ridotto resta quello precedente. Ricalcolati DVR e tensori rotazionali di tutti gli isotopologhi; confrontati sia bagno fisso che bagno variabile quadratico.','',
'CONFRONTI / MHz:']
for v in rows:lines.append(f"  {v['tag']}: RMS={v['RMS_MHz']:.9f}; limiti rispettati={v['within_original_limits']}")
lines += ['',f"Migliore candidato entro i limiti: {best['tag']}, RMS={best['RMS_MHz']:.9f} MHz; miglioramento {(1-best['RMS_MHz']/baseline)*100:.2f}% rispetto a {baseline:.9f} MHz.",
'RMS per isotopologo / MHz:']
for label,value in s['per_isotope_RMS_MHz'].items():lines.append(f'  {label}: {value:.9f}')
lines+=['','FUORI PIANO / gradi:']
for v in geo:
 if v['parameter'].startswith('U'):lines.append(f"  {v['parameter']}: {v['SE_candidate']:+.8f}")
soft=loaded['domain180_soft_only_diagnostic'][0]
lines+=['','DIAGNOSTICA DEI LIMITI:',
f"Con soli predicates morbidi, senza i limiti geometrici, RMS={soft['RMS_MHz']:.9f} MHz. Questa prova non e accettabile entro i limiti concordati; i maggiori sforamenti sono:"]
for v in soft['geometry_parameters']:
 if (v['kind']=='bond' and abs(v['delta_from_NERD'])>.00200001) or (v['kind']=='angle' and abs(v['delta_from_NERD'])>.3000001):lines.append(f"  {v['label']}: scostamento {v['delta_from_NERD']:+.8f} {v['unit']}")
lines+=['Una nuova ottimizzazione con ripristino dei limiti a partire da questa geometria torna al minimo RMS=0.283015949 MHz per il bagno fisso: il vantaggio della prova morbida non viene ottenuto entro gli stessi limiti.','',
'Conclusione: entro i limiti il guadagno addizionale e modesto. Restano residui molto maggiori dei circa 5 kHz sperimentali; non si dichiara una struttura SE definitiva, e i limiti attivi non consentono di interpretare la curvatura gaussiana come errore fisico SE. Il bagno variabile conserva le approssimazioni quadratiche documentate: il minore RMS non ne dimostra da solo la validita fisica completa.',
'', 'File: further_comparison.csv; further_geometry_parameters.csv; best_current.json.']
(OUT/'FURTHER_RESULTS.txt').write_text('\n'.join(lines)+'\n');(OUT/'best_current.json').write_text(json.dumps(dict(**best,source_result=str(OUT/best['tag']/'fixed_hyperfine/result.json'),reference='NERD',accepted_as_final_SE=False),indent=2)+'\n');print('\n'.join(lines))
