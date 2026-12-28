"""Format the completed remote optimization; no electronic calculation here."""
from pathlib import Path
import json,math,csv,os
ROOT=Path(os.environ.get('FAM_OPT_JOB_DIR',Path(__file__).resolve().parent))
r=json.loads((ROOT/'result.json').read_text());q=json.loads((ROOT/'request.json').read_text())
def sub(a,b):return [u-v for u,v in zip(a,b)]
def dot(a,b):return sum(u*v for u,v in zip(a,b))
def norm(v):return math.sqrt(dot(v,v))
def bond(x,ids):return norm(sub(x[ids[0]-1],x[ids[1]-1]))
def angle(x,ids):
 a,b,c=(x[i-1] for i in ids);u,v=sub(a,b),sub(c,b);return math.degrees(math.acos(max(-1.,min(1.,dot(u,v)/norm(u)/norm(v)))))
rows=[]
for ids in ((1,2),(1,3),(1,4),(3,5),(3,6),(2,1,3),(2,1,4),(3,1,4),(1,3,5),(1,3,6),(5,3,6)):
 fn=bond if len(ids)==2 else angle;nerd=fn(q['reference_NERD_A'],ids);value=fn(r['optimized_A'],ids);rows.append(dict(parameter=('R' if len(ids)==2 else 'A')+'('+','.join(map(str,ids))+')',unit='angstrom' if len(ids)==2 else 'degree',NERD=nerd,initial_nonplanar_SE=fn(r['initial_A'],ids),**{'optimized_'+r['method']:value},optimized_minus_NERD=value-nerd))
with (ROOT/'geometry_parameters.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lines=[f"FAM: ottimizzazione {r['method']}/{r['basis']} da struttura non planare",'',
f"Eseguita su Oracle. {r['method']}, base {r['basis']}, {q.get('method_details', 'griglia SuperFine')}. SCF Conver=10/XQC, Opt=VeryTight, NoSymm. Tutte le coordinate libere, nessun predicate e nessun vincolo di planarita. Geometria iniziale: candidato SE non planare del fit NERD piu recente.",'',
f"Passi di ottimizzazione: {r['optimization_steps']}",
f"Energia iniziale: {r['initial_electronic_energy_hartree']:.12f} Eh",f"Energia finale: {r['final_electronic_energy_hartree']:.12f} Eh",f"Variazione di energia: {r['electronic_energy_lowering_cm']:.6f} cm-1",'',
f"Massima distanza degli H dal piano C-O-N: {r['initial_planarity']['maximum_absolute_height_A']:.10f} -> {r['final_planarity']['maximum_absolute_height_A']:.10f} A",f"Numero frequenze immaginarie: {r['imaginary_frequency_count']}",f"Frequenza armonica minima: {r['minimum_harmonic_frequency_cm']:.6f} cm-1",f"Minimo armonico: {r['harmonic_minimum']}",'',
'Frequenze armoniche / cm-1:',', '.join(f'{v:.4f}' for v in r['harmonic_frequencies_cm']), '',
'Le distanze dal piano sono invarianti per rotazione e traslazione: il piano e definito dagli atomi C,O,N, non da un asse cartesiano scelto nel file. La ricerca verifica il bacino raggiunto da questo riferimento iniziale; non e una ricerca globale di tutti i punti stazionari.','',
'File: input.gjf, request.json, output.log, state.fchk, optimized.xyz, geometry_parameters.csv, result.json. Nessun nuovo calcolo anarmonico o DVR.']
(ROOT/'RISULTATO.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
