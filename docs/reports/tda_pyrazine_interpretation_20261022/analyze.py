"""Mode assignment, primary experimental anchors and controlled spectral contrasts."""
from pathlib import Path
import json,csv
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).parent;R=O.parent;P=R/'tda_vh_comparisons_20261022';C=8065.54393734921
modes=[];bands=[];contrasts=[];experiments=[]
def rows(path,data):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def symmetry(v,xyz,mass):
 # Conventional axes: X=normal(local z), Y=local x, Z=N--N(local y).
 chars=[]
 for signs in ([-1,1,-1],[1,-1,-1],[-1,-1,-1]):
  signs=np.array(signs);perm=np.argmin(np.linalg.norm(xyz[:,None,:]-xyz[None,:,:]*signs,axis=2),axis=1)
  assert np.max(np.linalg.norm(xyz-xyz[perm]*signs,axis=1))<1e-6
  a=v.reshape(-1,3);chars.append(float(np.sum(mass[:,None]*a*a[perm]*signs)/np.sum(mass[:,None]*a*a)))
 lookup={(1,1):'A',(1,-1):'B1',(-1,1):'B2',(-1,-1):'B3'}
 return lookup[tuple(1 if x>0 else -1 for x in chars[:2])]+('g' if chars[2]>0 else 'u'),min(abs(np.array(chars)))
def contrast(a,b,oa,ob):
 x=np.arange(-6000,24000,2.);aa=np.interp(x,a['wavenumbers_cm']-oa,a['density_au2_per_cm'],left=0,right=0);bb=np.interp(x,b['wavenumbers_cm']-ob,b['density_au2_per_cm'],left=0,right=0)
 return float(np.sum(abs(aa-bb))/np.sum(aa))
for env in ('vacuum','water'):
 fields=np.load(P/env/'force_fields.npz');ref=np.load(R/'tda_vh_case_audit_20261022/pyrazine'/env/'root_1.npz');xyz=ref['coordinates_bohr'];mass=np.array([12.]*4+[14.00307400443]*2+[1.00782503223]*4)
 for scale in ('raw','scaled'):
  model=np.load(P/env/(scale+'_VH')/'model.npz');li=np.linalg.eigh(fields['F0_'+scale])[1];lf=np.linalg.eigh(fields['F1_'+scale])[1];ii,jj=linear_sum_assignment(-abs(li.T@lf))
  match=dict(zip(jj,ii))
  ti=np.load(P/env/(scale+'_VH')/'TI_0K.npz');q=ti['line_columns_final_quanta'];strength=ti['line_columns_strength_au2']
  rule=json.loads((P/env/(scale+'_VH')/'TI_0K.json').read_text())['diagnostics']['strength_sum_rule']['total']
  ht=.5*np.sum(abs(model['dmu'])**2,axis=0)
  local=[]
  for k,w in enumerate(model['wf']):
   v=fields['Q']@lf[:,k];sym,purity=symmetry(v,xyz,mass);one=(q[:,k]==1)&(q.sum(axis=1)==1);two=(q[:,k]==2)&(q.sum(axis=1)==2)
   row=dict(environment=env,scaling=scale,mode=k+1,frequency_cm=float(w),symmetry=sym,symmetry_purity=float(purity),out_of_plane_fraction=float(np.sum(mass*v.reshape(-1,3)[:,2]**2)/np.sum(mass[:,None]*v.reshape(-1,3)**2)),Huang_Rhys=float(model['shift'][k]**2/2),matched_initial_mode=int(match[k]+1),initial_HT_fraction_percent=float(100*ht[match[k]]/ht.sum()),fundamental_percent=float(100*strength[one].sum()/rule),overtone_percent=float(100*strength[two].sum()/rule))
   local.append(row);modes.append(row)
  idx=list(np.argsort(strength)[::-1][:30]);idx+= [int(j) for j in np.where((q.sum(axis=1)==1)&((q[:,2]==1)|(q[:,6]==1)))[0] if int(j) not in idx]
  for j in idx:
   assignment='+'.join((str(int(n))+'x' if n>1 else '')+'m'+str(k+1) for k,n in enumerate(q[j]) if n) or '0-0'
   bands.append(dict(environment=env,scaling=scale,assignment=assignment,offset_cm=float(ti['line_columns_wavenumber_cm'][j]-model['origin_cm']),strength_percent=float(100*strength[j]/rule),FC_percent=float(100*ti['line_columns_FC_strength_au2'][j]/rule),HT_percent=float(100*ti['line_columns_HT_strength_au2'][j]/rule),interference_percent=float(100*ti['line_columns_interference_au2'][j]/rule)))
  if env=='vacuum':
   experiments.append(dict(scaling=scale,observable='origin',experimental_cm=30876.,calculated_cm=float(model['origin_cm']),error_cm=float(model['origin_cm']-30876.),mode=0))
   # Predeclared assignment by symmetry and rank, not by proximity to experiment.
   for name,sym,ex in [('6a','Ag',583.),('10a','B1g',383.),('16b','B3u',467./2)]:
    candidates=[a for a in local if a['symmetry']==sym];a=min(candidates,key=lambda a:a['frequency_cm'])
    factor=2 if name=='16b' else 1
    experiments.append(dict(scaling=scale,observable=name+(' overtone' if factor==2 else ''),experimental_cm=ex*factor,calculated_cm=a['frequency_cm']*factor,error_cm=(a['frequency_cm']-ex)*factor,mode=a['mode']))
  parallel=np.load(O/env/(scale+'_parallel_model.npz'))
  for temp in (0,300):
   vg=dict(np.load(P/env/(scale+'_VG')/f'TD_{temp}K_fine.npz'));vh=dict(np.load(P/env/(scale+'_VH')/f'TD_{temp}K_fine.npz'));mid=dict(np.load(O/env/f'{scale}_parallel_{temp}K_fine.npz'));base=dict(np.load(O/env/f'{scale}_parallel_{temp}K_base.npz'))
   vgorigin=float(np.load(P/env/(scale+'_VG')/'model.npz')['origin_cm']);o=float(parallel['origin_cm']);vho=float(model['origin_cm'])
   contrasts.append(dict(environment=env,scaling=scale,temperature_K=temp,frequency_step_origin_meV=(o-vgorigin)/C*1000,mixing_step_origin_meV=(vho-o)/C*1000,frequency_step_shape_L1=contrast(vg,mid,vgorigin,o),mixing_step_shape_L1=contrast(mid,vh,o,vho),full_shape_L1=contrast(vg,vh,vgorigin,vho),step_halving_L1=contrast(mid,base,o,o)))
rows(O/'modes.csv',modes);rows(O/'bands.csv',bands);rows(O/'experimental_anchors.csv',experiments);rows(O/'separation.csv',contrasts)
report=dict(experimental_source=dict(doi='10.1063/1.1315359',page=8001,url='https://tohoku.repo.nii.ac.jp/record/4866/files/JChemPhys_113_8000.pdf',origin_cm=30876,spacing_cm={'6a':583,'10a':383,'5':517,'2x16b':467},intensity_scope='MPI detection is state-dependent; no quantitative absorption intensity ratios or RMS profile error inferred from this experiment'),assignment='D2h characters on analytic eigenvectors, axes X=plane normal, Z=N-N. The unique b1g assignment is independently verified. No experimental 4/5 assignment is made for the two b2g modes; the historical 517 cm^-1 marker is retained as an unassigned b2g band.',experimental_comparison=experiments,separation=contrasts,scope='Path-dependent controlled model decomposition, not an additive error budget. Eigenvalues fixed to VH; matched eigenvectors aligned to S0 for intermediate. Gradient and dipoles fixed in common Cartesian chart; displacement and relaxation recomputed. Absolute comparison retains frozen posterior offset. No fit to experiment.')
qualification=[]
for env in ('vacuum','water'):
 for scale in ('raw','scaled'):
  m=np.load(O/env/(scale+'_parallel_model.npz'));vh=np.load(P/env/(scale+'_VH')/'model.npz');base=json.loads((O/env/'summary.json').read_text())[scale]
  for temp in (0,300):
   d=json.loads((O/env/f'{scale}_parallel_{temp}K_fine.json').read_text())['diagnostics']
   qualification.append(dict(environment=env,scaling=scale,temperature_K=temp,**base,maximum_final_frequency_difference_cm=float(max(abs(m['wf']-vh['wf']))),map_orthogonality_error=float(np.linalg.norm(m['J'].T@m['J']-np.eye(24))),zero_time_error=d['zero_time_error'],time_window_converged=d['time_window_converged']))
report['qualification']=qualification
(O/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
plt.rcParams.update({'font.size':9});fig,ax=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
for col,env in enumerate(('vacuum','water')):
 for label,folder,origin,style in [('VG',P/env/'raw_VG',None,'--'),('Frequencies only',O/env,None,':'),('VH',P/env/'raw_VH',None,'-')]:
  if label=='Frequencies only':a=np.load(folder/'raw_parallel_0K_fine.npz');origin=float(np.load(folder/'raw_parallel_model.npz')['origin_cm'])
  else:a=np.load(folder/'TD_0K_fine.npz');origin=float(np.load(folder/'model.npz')['origin_cm'])
  ax[0,col].plot(a['wavenumbers_cm']-origin,a['density_au2_per_cm'],style,label=label)
 ax[0,col].set(xlim=(-150,1800),title=env+' / 0 K',xlabel='Energy above calculated origin (cm$^{-1}$)',ylabel='Strength density (a.u.)');ax[0,col].legend()
 b=[r for r in bands if r['environment']==env and r['scaling']=='raw' and r['offset_cm']<1800][:12]
 ax[1,col].vlines([r['offset_cm'] for r in b],0,[r['strength_percent'] for r in b]);
 for r in b[:7]:ax[1,col].annotate(r['assignment'],(r['offset_cm'],r['strength_percent']),xytext=(2,3),textcoords='offset points',fontsize=7,rotation=60)
 if env=='vacuum':
  for x,name in [(383,'10a'),(467,'2x16b'),(517,'b2g'),(583,'6a')]:ax[1,col].axvline(x,color='gray',alpha=.35);ax[1,col].text(x,30,name,rotation=90,fontsize=7)
 ax[1,col].set(xlim=(-100,1800),ylim=(0,42),xlabel='Energy above origin (cm$^{-1}$)',ylabel='Integrated line strength (%)',title='VH lines; gray: experimental positions' if env=='vacuum' else 'VH lines (ALPB water)')
fig.savefig(O/'interpretation.pdf');fig.savefig(O/'interpretation.png',dpi=160)
print(json.dumps(report,indent=2))
