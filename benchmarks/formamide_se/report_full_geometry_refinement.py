"""Report completed FAM refinements and their numerical/QM provenance."""
from pathlib import Path
import os,json,csv
ROOT=Path(os.environ.get('FAM_CAMPAIGN_ROOT',Path(__file__).resolve().parent))
OUT=ROOT/'full_geometry_refinement_fits'
old=json.loads((ROOT/'full_geometry_all_predicate_fits/fully_nonplanar/fixed_hyperfine/summary.json').read_text())
rows=[]
for p in sorted(OUT.glob('*/fixed_hyperfine/summary.json')):
 s=json.loads(p.read_text());r=json.loads((p.parent/'result.json').read_text())
 rows.append((p.parent.parent.name,s,r))
valid=[r for r in rows if r[0].startswith('domain180_') and r[1]['success'] and r[1]['minimum_constraint_slack'] is not None and r[1]['minimum_constraint_slack']>=-1e-7 and r[2]['physical_parameterization']['provenance']['tensor_source'].endswith('/fixed')]
if not valid:raise RuntimeError('No completed admissible domain180 refinement')
tag,s,r=min(valid,key=lambda v:v[1]['RMS_MHz'])
(OUT/'best.json').write_text(json.dumps(dict(tag=tag,summary=s,result_path=str(OUT/tag/'fixed_hyperfine/result.json'),accepted_as_final_SE=False),indent=2)+'\n')
geo=[]
for v in s['geometry_parameters']:
 prev=next(x for x in old['geometry_parameters'] if x['label']==v['label'])
 geo.append(dict(parameter=v['label'],unit=v['unit'],NERD=v['NERD'],previous=prev['NH2_predicates'],refined=v['NH2_predicates'],delta_NERD=v['delta_from_NERD'],standard_uncertainty=None))
p=r['physical_parameterization']
for v,z in zip(p['predicates'],p['predicate_standardized_residuals']):
 if v['label_pattern'].startswith('U'):
  geo.append(dict(parameter=v['label_pattern'],unit='degree',NERD=v['value'],previous=None,refined=v['value']+z*v['sigma'],delta_NERD=z*v['sigma'],standard_uncertainty=None))
with (OUT/'all_geometry_parameters.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(geo[0]));w.writeheader();w.writerows(geo)
delta=[]
for label in ('parent','13C','15N','D_syn','D_anti'):
 oldd=json.loads((ROOT/'variable_bath_isotopes/2D'/label/'result.json').read_text())['models']['fixed']['DeltaVib_MHz']
 newd=json.loads((ROOT/'root_cause_audit/domain_180/2D'/label/'result.json').read_text())['models']['fixed']['DeltaVib_MHz']
 for axis,a,b in zip('ABC',oldd,newd):delta.append(dict(isotopologue=label,axis=axis,previous_DeltaVib_MHz=a,extended_domain_DeltaVib_MHz=b,difference_MHz=b-a))
with (OUT/'isotope_DeltaVib_comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(delta[0]));w.writeheader();w.writerows(delta)
audit=json.loads((OUT/'quadrupole_normalization_audit.json').read_text());control=json.loads((OUT/'fixed_published_hyperfine_control.json').read_text())
lines=['FAM: miglioramento del fit completo con geometria non planare','',
'Stessi 60 dati MW, tutti e cinque gli isotopologhi, nessuna esclusione e nessun nuovo calcolo QM. Esecuzione numerica: Mac Studio. Tutte le 12 coordinate ESALC-I native ORACLE/SMITH libere; predicates NERD su tutti i legami, angoli di valenza, torsione e due fuori piano. Limiti rigidi su legami +/-0.002 A, angoli di valenza +/-0.3 gradi; fuori piano con sigma 3 gradi, non fissati alla planarita. Torsione nativa entro +/-10 gradi. Quartiche Watson e parametri iperfini pubblicati fissi.','',
'CORREZIONE GENERALE LOCK:',
'La contrazione quadrupolare lasciava un tensore nucleare a elemento ridotto unitario privo della normalizzazione al tensore cartesiano chi. Il fattore fisico e 1/[6 (I 2 I; -I 0 I)]. Per I=1 vale sqrt(5/6). La correzione e applicata una sola volta nella contrazione scalare comune alle vie rotore rigido e LAM, senza modificare i tensori rank-2 generici.',
f"Controllo indipendente di {len(audit['rows'])} energie quadrupolari di rotore lineare, N=1,2,3 e I=1,3/2,2,5/2,3: massimo scarto analitico {audit['maximum_error_MHz']:.3e} MHz.",
f"Controllo spettroscopico con soli ABC indipendenti e iperfine pubblicate fisse: RMS {control['metrics']['rms_residual_MHz']:.9f} MHz. Questo e un controllo dell Hamiltoniano, non un fit strutturale SE.",'',
'DVR ISOTOPICO:',
'Esteso a tutti gli isotopologhi il dominio q1=[-1.8,+1.8], mantenendo il dominio q2 e il passo precedenti. Tutti i potenziali provengono dalle funzioni analitiche BO + risposta quadratica + ZPE isotopico gia archiviate. Nessun nuovo gradiente, Hessiano o punto elettronico. Stesso VPT2 isotopico e stessa sottrazione armonica del modello ridotto. L estensione riguarda soltanto la griglia numerica DVR e la contrazione delle funzioni analitiche.',
'Per il parent era gia disponibile il confronto q1=+/-1.75 contro +/-1.8: DeltaA cambia ancora di 0.07774 MHz; non si dichiara accuratezza delle correzioni al livello dei kHz. Le approssimazioni del bagno quadratico rimangono quelle documentate nella campagna.','',
'RMS COMPLESSIVO / MHz:',f"  Fit precedente: {old['RMS_MHz']:.9f}"]
for name,t,_ in rows:lines.append(f"  {name}: {t['RMS_MHz']:.9f}; convergenza={t['success']}")
lines += ['',f"Migliore candidato sul dominio esteso: {tag}; RMS {s['RMS_MHz']:.9f} MHz; riduzione {(1-s['RMS_MHz']/old['RMS_MHz'])*100:.2f}% rispetto al precedente.",
'RMS per isotopologo (precedente -> raffinato) / MHz:']
for label in old['per_isotope_RMS_MHz']:lines.append(f"  {label}: {old['per_isotope_RMS_MHz'][label]:.9f} -> {s['per_isotope_RMS_MHz'][label]:.9f}")
lines+=['','FUORI PIANO / gradi:']
for v in geo:
 if v['parameter'].startswith('U'):lines.append(f"  {v['parameter']}: {v['refined']:+.8f}")
lines+=['',f"Residui parent A0,B0,C0 rispetto al fit MW pubblicato / MHz: {', '.join(f'{v:+.8f}' for v in s['parent_ABC_residual_MHz'])}.",
f"Rango dei dati: {s['data_rank']}/{s['variables']}. Minimo slack dei limiti geometrici: {s['minimum_constraint_slack']:.3e}.",
'Il risultato e ancora un minimo locale condizionato ai DeltaVib del modello. Il disaccordo residuo supera la precisione delle righe; non e dichiarata una struttura SE definitiva e non si assegnano errori fisici dalla sola curvatura gaussiana, con limiti attivi e correzioni teoriche fissate.',
'', 'File: all_geometry_parameters.csv; isotope_DeltaVib_comparison.csv; best.json; singoli request/result/summary per ogni ripartenza.']
(OUT/'RISULTATO.txt').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
