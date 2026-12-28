import hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matrix_kinetics.advanced_tunneling import SCTPath
from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
from matrix_kinetics.reaction_path_core import ReactionAsymmetricCore,PathLengthShearedCore
from matrix_kinetics.switched_continuation import SwitchedPathContinuation

out=Path('results')
a=json.loads((out/'constrained_rates_s4_e192_g65.json').read_text());b=json.loads((out/'constrained_rates_s8_e384_g129.json').read_text())
old=np.array(a['statistics']['rates']);rates=np.array(b['statistics']['rates']);change=rates/old-1
assert np.max(abs(change))<.001
SCTST=np.array([5.257506801771577e-28,4.447018462380362e-24,1.2877144558543777e-21,6.434813117572154e-20])
Wagner=np.array([7.819795699027545e-26,1.9575822910556704e-23,2.1969662270771335e-21,8.245508799358837e-20])
SCT=np.array([3.439434558230493e-25,8.155708320440639e-23,5.643587656167603e-21,1.5228417787274512e-19])
refs=np.array([4.6e-25,5.7e-23,3.1e-21,8.4e-20]);T=np.array(a['temperatures_K'])
summary=dict(temperatures_K=T.tolist(),SCTST=SCTST.tolist(),Wagner=Wagner.tolist(),SCT=SCT.tolist(),new_hybrid=rates[3].tolist(),old_hybrid=rates[0].tolist(),
    new_over_SCTST=(rates[3]/SCTST).tolist(),deviations_from_reference_percent=(100*(rates[3]/refs-1)).tolist(),references=refs.tolist(),
    reference_types=['SCI CBE','SCI CBE','MCTDH CBE','MCTDH CBE'],maximum_combined_refinement_relative_change=float(np.max(abs(change))),
    combined_refinement_change=change.tolist(),new_source_calls=0,compute_host='Mac Studio di Vincenzo',
    molecular_accuracy_claim='improvement over local SCTST; no universal superiority over independent references or standalone SCT',
    source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in [Path('qualify_hch4_reaction_core.py'),Path('inputs/prepared.npz'),Path('inputs/partition.json'),Path('code/matrix_kinetics/reaction_path_core.py'),Path('code/matrix_kinetics/switched_continuation.py')]})
(out/'qualification_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['T_K,SCTST,Wagner,previous_hybrid,reaction_energy_only,global_IRC_lengths,equal_energy_IRC,reference,reference_method']
tex=[r'\begin{tabular}{rrrrrr}',r'\hline',r'$T$/K & Scale & SCTST & Wagner & Constrained & Reference\\',r'\hline']
for i,t in enumerate(T):
    lines.append(','.join(map(str,[t,SCTST[i],Wagner[i],rates[0,i],rates[1,i],rates[2,i],rates[3,i],refs[i],summary['reference_types'][i]])))
    power=[-25,-23,-21,-20][i]
    tex.append(f'{int(t)} & $10^{{{power}}}$ & '+' & '.join(f'{v/10.**power:.3f}'for v in [SCTST[i],Wagner[i],rates[3,i],refs[i]])+r'\\')
tex.extend([r'\hline',r'\end{tabular}'])
(out/'rates_comparison.csv').write_text('\n'.join(lines)+'\n');(out/'rates_comparison.tex').write_text('\n'.join(tex)+'\n')
p=np.load('inputs/prepared.npz');keep=p['keep'];values=p['values'];j=np.flatnonzero(keep)[0]
path=SCTPath(p['arc'],values[:,0],p['mass'],p['turn'],p['curvature'],'native_regularized_HDC_path','HCH4:SMITH:C3v','curvilinear_surface',True)
abc=[float(p[k][j])for k in ['A_cm','B_cm','C_cm']]
c=ReactionAsymmetricCore(*abc,reaction_energy_cm=-121.32895246433691)
m=SwitchedPathContinuation(path,PathLengthShearedCore.from_reaction_path(c,path,geometry_nodes=129));o=SwitchedPathContinuation(path,ActionEquivalentEckartCore(*abc))
x=np.linspace(-1.2,1.,2001)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
f,ax=plt.subplots(1,2,figsize=(9.2,3.7))
ax[0].plot(x,m.source(x),label='SCT path',color='#147b91')
ax[0].plot(x,o.potential(x),label='Symmetric continuation',color='#999999',ls='--')
ax[0].plot(x,m.potential(x),label='Reaction + IRC constraints',color='#c24f23',lw=2)
ax[0].set(xlabel=r'Action coordinate / bohr $\sqrt{u}$',ylabel=r'Ground-channel energy / cm$^{-1}$',ylim=(10700,14600),title='(a) Spatial construction')
ax[0].legend(frameon=False,fontsize=8)
for v,label,color in [(SCTST,'Local SCTST','#76539a'),(Wagner,'SCTST + Wagner','#28896c'),(rates[3],'Constrained SCTST + SCT','#c24f23')]:
    ax[1].semilogy(T,v,'o-',color=color,label=label,ms=4)
ax[1].semilogy(T[:2],refs[:2],'ks',label='Same-PES instanton',ms=5,mfc='white')
ax[1].semilogy(T[2:],refs[2:],'k*',label='Same-PES MCTDH',ms=8)
ax[1].set(xlabel='Temperature / K',ylabel=r'$k$ / cm$^3$ molecule$^{-1}$ s$^{-1}$',title='(b) Common statistical treatment')
ax[1].legend(frameon=False,fontsize=7,loc='lower right')
f.tight_layout();f.savefig(out/'reaction_core_comparison.pdf');f.savefig(out/'reaction_core_comparison.png',dpi=180)
print(json.dumps(summary,indent=2))
