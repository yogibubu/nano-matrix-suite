"""Tabulate completed remote full-geometry fits; no numerical fitting here."""
from pathlib import Path
import json,csv,os
ROOT=Path(os.environ.get('FAM_CAMPAIGN_ROOT',Path(__file__).resolve().parent))
previous=ROOT/'nonplanar_NH2_predicate_fits/previous_nonplanar'
main=ROOT/'full_geometry_all_predicate_fits/fully_nonplanar/fixed_hyperfine'
strict=ROOT/'full_geometry_strict_predicate_fits/fully_nonplanar/fixed_hyperfine'
summaries=[json.loads((p/'summary.json').read_text()) for p in (previous,main,strict)]
results=[json.loads((p/'result.json').read_text()) for p in (previous,main,strict)]
rows=[]
for idx,v in enumerate(summaries[1]['geometry_parameters']):
 old=next(x for x in summaries[0]['geometry_parameters'] if x['label']==v['label'])
 tight=next(x for x in summaries[2]['geometry_parameters'] if x['label']==v['label'])
 rows.append(dict(parameter=v['label'],unit=v['unit'],NERD=v['NERD'],previous_fit=old['NH2_predicates'],all_free_soft_OOP=v['NH2_predicates'],all_free_hard_OOP=tight['NH2_predicates'],delta_NERD_soft_OOP=v['delta_from_NERD'],delta_NERD_hard_OOP=tight['delta_from_NERD'],standard_uncertainty=None))
for label in ('U(1,2,3,4)','U(3,1,5,6)'):
 vals=[]
 for r in results[1:]:
  p=r['physical_parameterization'];entry=next((v,z) for v,z in zip(p['predicates'],p['predicate_standardized_residuals']) if v['label_pattern']==label)
  vals.append(entry[0]['value']+entry[0]['sigma']*entry[1])
 rows.append(dict(parameter=label,unit='degree',NERD=0.,previous_fit=0.,all_free_soft_OOP=vals[0],all_free_hard_OOP=vals[1],delta_NERD_soft_OOP=vals[0],delta_NERD_hard_OOP=vals[1],standard_uncertainty=None))
with (main.parent/'all_geometry_parameters.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lines=['FAM: fit completo, tutte le 12 coordinate geometriche libere','',
'ESALC-I native ORACLE/SMITH; nessun parametro geometrico fissato esattamente, nessuna planarita esatta. Stesse 60 righe, cinque isotopologhi e tensori DeltaVib isotopici 2D del confronto precedente. Quartiche Watson e parametri iperfini mantenuti fissi in tutti questi confronti. Nessun nuovo QM; fit eseguiti su Mac Studio.','',
'Predicates su tutti i legami (sigma 0.002 A), tutti gli angoli di valenza (sigma 0.3 gradi), torsione C-N D(2,1,3,6) (sigma 3 gradi) e i due fuori piano U_C, U_N (sigma 0.3 gradi), centrati su NERD. I predicates morbidi sono residui aggiunti all obiettivo pesato delle righe, non uguaglianze esatte. I limiti rigidi su tutti i legami e angoli di valenza sono +/-0.002 A e +/-0.3 gradi. La torsione nativa mantiene il limite precedente di +/-10 gradi.','',
'CONFRONTO DEI LIMITI FUORI PIANO:',
'1. Fuori piano con predicates morbidi sigma=0.3 gradi: nessun limite rigido aggiuntivo sui due U.',
'2. Predicates con anche limiti rigidi |U_C|,|U_N|<=0.3 gradi. Le coordinate restano libere dentro gli intervalli.','',
'RMS COMPLESSIVO, tutte le 60 righe / MHz:',
f"  Precedente (planarita locali esatte): {summaries[0]['RMS_MHz']:.9f}",
f"  Tutti liberi, fuori piano morbidi:    {summaries[1]['RMS_MHz']:.9f}",
f"  Tutti liberi, fuori piano +/-0.3:     {summaries[2]['RMS_MHz']:.9f}",
f"  Riduzione RMS del primo nuovo fit:   {(1-summaries[1]['RMS_MHz']/summaries[0]['RMS_MHz'])*100:.2f}%",'',
'RMS / MHz per isotopologo (precedente; fuori piano morbidi; fuori piano rigidi):']
for label in summaries[0]['per_isotope_RMS_MHz']:
 lines.append('  '+label+': '+ '; '.join(f"{s['per_isotope_RMS_MHz'][label]:.9f}" for s in summaries))
lines+=['','SCARTI PARAMETRI FUORI PIANO RISPETTO A NERD / gradi:']
for v in rows:
 if v['parameter'].startswith('U'):lines.append(f"  {v['parameter']}: {v['all_free_soft_OOP']:+.8f} (morbido), {v['all_free_hard_OOP']:+.8f} (rigido)")
lines+=['',
'Il fit con RMS 0.460 MHz richiede quindi fuori piano di circa 3-4 gradi, oltre 0.3 gradi. Il fit che rispetta 0.3 gradi anche sui fuori piano ha RMS 0.861 MHz. Questi due diversi intervalli ammissibili non sono intercambiabili.','',
'Rango dei dati: 12/12 per entrambi i nuovi fit; convergenza SLSQP raggiunta. Sono minimi locali dei rispettivi obiettivi vincolati. Nel primo fit C-H e l angolo N-C-H sono ai limiti; nel secondo sono attivi anche C-O e i due limiti fuori piano. Non si assegnano errori fisici SE da questa sola curvatura locale: i DeltaVib sono fissati e rimane disaccordo con lo spettro.','',
'Tabella completa: all_geometry_parameters.csv. Nessun dato o isotopologo escluso.']
(main.parent/'RISULTATO.txt').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
