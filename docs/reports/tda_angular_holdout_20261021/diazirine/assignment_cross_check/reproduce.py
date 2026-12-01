import sys,os,json
from pathlib import Path
repo=Path(__file__).resolve().parents[5]
sys.path.insert(0,str(repo/'tools/qualification'))
import compare_tda_orbital_references as previous
from dataclasses import asdict
import numpy as np
from matrix_gfn2 import GFN2Calculator,grimme_xtb_stda,read_wfn_xtb
from matrix_apoc import match_excited_states
from matrix_gfn2.basis import atomic_multipole_integrals
from matrix_gfn2.tda_two_photon import _cartesian_basis_functions
folder=repo/'docs/reports/tda_angular_holdout_20261021/diazirine/assignment_cross_check';folder.mkdir(exist_ok=True)
geometry=folder.parent/'geometry.xyz';rows=[r.split() for r in geometry.read_text().splitlines()[2:]]
atoms=tuple(r[0] for r in rows);coordinates=np.array([[float(x) for x in r[1:4]] for r in rows])
coord='$coord\n'+''.join(' '.join(f'{x:.16g}' for x in p/previous.BOHR)+f' {a.lower()}\n' for a,p in zip(atoms,coordinates))+'$end\n'
(folder/'geometry.coord').write_text(coord)
home=Path('/tmp/matrix-tda-xtb4stda-20261021')
previous.run([str(home/'_build/xtb4stda'),'geometry.coord'],folder,'xtb4stda.out',dict(os.environ,XTB4STDAHOME=str(home)))
external=read_wfn_xtb(folder/'wfn.xtb',model_id='GRIMME-XTB4STDA-STDA2-WFN.v1')
resident=GFN2Calculator(atoms,temperature_kelvin=0.).evaluate(coordinates,retain_orbitals=True,compute_bond_orders=False,compute_cm5=False).orbital_state
states=[]; funcs=[];results=[]
for s in [resident,external]:
 result=grimme_xtb_stda(s,roots=100000,spectral_range_ev=12.)
 functions=_cartesian_basis_functions(s);overlap,_,_=atomic_multipole_integrals(functions)
 desc,st=previous.describe(s,result,np.zeros((sum(result.excitation_energies_hartree>0),6)),functions,overlap,'sy')
 states.append(st);funcs.append(functions);results.append(desc)
overlap,_,_=atomic_multipole_integrals(funcs[0]+funcs[1]);n=len(funcs[0])
cross=resident.basis.spherical_to_cartesian.T@overlap[:n,n:]@external.basis.spherical_to_cartesian
matches=match_excited_states(states[0][:12],states[1][:30],cross,overlap_reference=resident.overlap,overlap_candidate=external.overlap)
report={'matches':[asdict(m) for m in matches],'resident_states':results[0][:12],'xtb4stda_states':results[1][:30]}
(folder/'assignment.json').write_text(json.dumps(report,indent=2)+'\n')
for model,desc in zip(['GFN2','xtb4stda'],results):print(model,[(r['root'],round(r['energy_ev'],4),r['character'],r['transition_parities']) for r in desc[:8]])
print('matches',report['matches'][:4])
