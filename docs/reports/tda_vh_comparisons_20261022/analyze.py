"""Quantify all three controlled comparisons and generate publication figures."""
from pathlib import Path
import json,csv
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).parent;ROOT=OUT.parents[2];CM_EV=8065.54393734921
report=dict(molecule='pyrazine',transition='S0 -> S1 n-pi*',environments={},qualification={},
 scope='Frozen local harmonic postprocessing, no new fit or electronic derivative; same ground descriptors for both force fields; all energy axes include the previous common constant n-pi* offset',contrast_interpolation='piecewise linear fine-TD densities on a 2 cm^-1 common grid, absolute spectra without fitted alignment or intensity renormalization; additional origin-relative contrasts subtract each calculated harmonic origin')
data={};comparison_rows=[];component_rows=[];frequency_rows=[]
def read(path):return json.loads(path.read_text())
def peak(x,y):
 k=int(np.argmax(y));position=x[k]
 if 0<k<len(y)-1 and min(y[k-1:k+2])>0:
  v=np.log(y[k-1:k+2]);a=.5*(v[0]+v[2]-2*v[1]);b=.5*(v[2]-v[0]);delta=-b/(2*a)
  if abs(delta)<=1:position+=delta*(x[1]-x[0])
 return float(position/CM_EV)
def contrast(a,b,origin_a=0.,origin_b=0.):
 a={**a,'wavenumbers_cm':a['wavenumbers_cm']-origin_a*CM_EV};b={**b,'wavenumbers_cm':b['wavenumbers_cm']-origin_b*CM_EV}
 lo=min(a['wavenumbers_cm'][0],b['wavenumbers_cm'][0]);hi=max(a['wavenumbers_cm'][-1],b['wavenumbers_cm'][-1]);x=np.arange(lo,hi,2.)
 aa=np.interp(x,a['wavenumbers_cm'],a['density_au2_per_cm'],left=0,right=0);bb=np.interp(x,b['wavenumbers_cm'],b['density_au2_per_cm'],left=0,right=0)
 return float(np.sum(abs(aa-bb))*2/(np.sum(aa)*2))
for env in ('vacuum','water'):
 envrows={};d=OUT/env;fields=np.load(d/'force_fields.npz');factors=read(d/'primitive_factors.json')
 for state,key in [('S0','wi'),('S1','wf')]:
  raw=np.linalg.eigh(fields['F0_raw' if state=='S0' else 'F1_raw'])[1];scaled=np.linalg.eigh(fields['F0_scaled' if state=='S0' else 'F1_scaled'])[1]
  overlap=abs(raw.T@scaled);ii,jj=linear_sum_assignment(-overlap)
  wr=np.load(d/'raw_VH/model.npz')[key];ws=np.load(d/'scaled_VH/model.npz')[key]
  for i,j in zip(ii,jj):frequency_rows.append(dict(environment=env,state=state,raw_mode=int(i+1),scaled_mode=int(j+1),raw_cm=float(wr[i]),scaled_cm=float(ws[j]),change_cm=float(ws[j]-wr[i]),overlap=float(overlap[i,j])))
 for tag in ('raw_VH','scaled_VH','raw_VG','scaled_VG'):
  folder=d/tag;m=np.load(folder/'model.npz');wi=m['wi'];wf=m['wf'];ti=read(folder/'TI_0K.json');rule=ti['diagnostics']['strength_sum_rule']['total']
  J=m['J'];participation=np.mean(1/np.sum(abs(J)**4,axis=1))
  row=dict(origin_ev=float(m['origin_cm']/CM_EV),vertical_ev=float(m['vertical_gap_cm']/CM_EV),
   zpe0_ev=float(.5*wi.sum()/CM_EV),zpe1_ev=float(.5*wf.sum()/CM_EV),delta_zpe_ev=float(.5*(wf.sum()-wi.sum())/CM_EV),
   quadratic_relaxation_ev=float((m['vertical_gap_cm']-m['relaxed_gap_cm'])/CM_EV),
   initial_min_cm=float(min(wi)),initial_max_cm=float(max(wi)),final_min_cm=float(min(wf)),final_max_cm=float(max(wf)),
   mean_duschinsky_participation=float(participation),TI_captured_fraction=ti['diagnostics']['captured_fraction'],TI_converged=ti['diagnostics']['converged'],
   TI_transitions=ti['diagnostics']['evaluated_transitions'],TI_omission_relative=float(ti['diagnostics']['omitted_strength_bound_au2']/rule),temperatures={})
  np.savetxt(folder/'normal_frequencies.csv',np.c_[wi,wf],delimiter=',',header='sorted_initial_cm,sorted_final_cm',comments='');np.savetxt(folder/'duschinsky.csv',J,delimiter=',')
  for temp in (0,300):
   a=dict(np.load(folder/f'TD_{temp}K_base.npz'));b=dict(np.load(folder/f'TD_{temp}K_fine.npz'));meta=read(folder/f'TD_{temp}K_fine.json');diag=meta['diagnostics'];strength=diag['zero_time_sum_rule']['total']
   x=b['wavenumbers_cm'];y=b['density_au2_per_cm'];dx=x[1]-x[0];common=(x>=a['wavenumbers_cm'][0])&(x<=a['wavenumbers_cm'][-1])
   step_error=float(sum(abs(np.interp(x[common],a['wavenumbers_cm'],a['density_au2_per_cm'])-y[common]))*dx/strength)
   fc=b['component_densities_au2_per_cm_FC'];ht=b['component_densities_au2_per_cm_HT'];inter=b['component_densities_au2_per_cm_interference']
   closure=float(max(abs(y-fc-ht-inter)))
   components=dict(FC_percent=float(fc.sum()*dx/strength*100),HT_percent=float(ht.sum()*dx/strength*100),net_interference_percent=float(inter.sum()*dx/strength*100),
     absolute_interference_percent=float(sum(abs(inter))*dx/strength*100),FCHT_vs_FC_L1_percent=float(sum(abs(y-fc))*dx/strength*100))
   t=dict(peak_ev=peak(x,y),centroid_ev=float((x*y).sum()*dx/strength/CM_EV),step_halving_relative_L1=step_error,
     time_window_converged=diag['time_window_converged'],zero_time_error=diag['zero_time_error'],negative_density_area_au2=diag['negative_density_area_au2'],component_closure_max=closure,components=components)
   if tag=='raw_VH':
    old=np.load(ROOT/'docs/reports/tda_vh_case_audit_20261022/pyrazine'/env/f'TD_{temp}K_fine.npz')
    t['previous_raw_reference_relative_L1']=float(sum(abs(y-old['density_au2_per_cm']))*dx/strength)
   if temp==0:
    lines=np.load(folder/'TI_0K.npz');w=lines['line_columns_wavenumber_cm'];s=lines['line_columns_weighted_strength_au2'];ti_density=np.zeros_like(y)
    for center,value in zip(w,s):
     lo=np.searchsorted(x,center-720);hi=np.searchsorted(x,center+720)
     ti_density[lo:hi]+=value*np.exp(-.5*((x[lo:hi]-center)/80.)**2)/(80*np.sqrt(2*np.pi))
    row['TI_TD_relative_L1']=float(sum(abs(ti_density-y))*dx/strength)
    np.savetxt(folder/'sticks_0K.csv',np.c_[w,w/CM_EV,s],delimiter=',',header='wavenumber_cm,energy_eV,strength_au2',comments='')
   mask=(x/CM_EV>=2.5)&(x/CM_EV<=5.5)
   np.savetxt(folder/f'spectrum_{temp}K.csv',np.c_[x[mask]/CM_EV,y[mask]*CM_EV,fc[mask]*CM_EV,ht[mask]*CM_EV,inter[mask]*CM_EV],delimiter=',',header='energy_eV,FCHT_per_eV,FC_per_eV,HT_per_eV,interference_per_eV',comments='')
   t['published_csv_captured_fraction']=float(y[mask].sum()*dx/strength)
   row['temperatures'][str(temp)]=t;data[env,tag,temp]=b
   component_rows.append(dict(environment=env,model=tag,temperature_K=temp,**components))
  row['qualified']=bool(row['TI_converged'] and row['TI_TD_relative_L1']<=row['TI_omission_relative']+1e-7 and all(t['step_halving_relative_L1']<1e-6 and t['time_window_converged'] and t['component_closure_max']<1e-12 for t in row['temperatures'].values()))
  envrows[tag]=row;comparison_rows.append(dict(environment=env,model=tag,origin_ev=row['origin_ev'],delta_zpe_ev=row['delta_zpe_ev'],quadratic_relaxation_ev=row['quadratic_relaxation_ev'],peak_0K_ev=row['temperatures']['0']['peak_ev'],peak_300K_ev=row['temperatures']['300']['peak_ev'],initial_min_cm=row['initial_min_cm'],initial_max_cm=row['initial_max_cm'],final_min_cm=row['final_min_cm'],final_max_cm=row['final_max_cm']))
 contrasts={}
 for scaling in ('raw','scaled'):
  vh=envrows[scaling+'_VH'];vg=envrows[scaling+'_VG']
  contrasts[scaling+'_VG_vs_VH']=dict(origin_difference_ev=vg['origin_ev']-vh['origin_ev'],peak_0K_difference_ev=vg['temperatures']['0']['peak_ev']-vh['temperatures']['0']['peak_ev'],spectral_L1_0K=contrast(data[env,scaling+'_VH',0],data[env,scaling+'_VG',0]),spectral_L1_300K=contrast(data[env,scaling+'_VH',300],data[env,scaling+'_VG',300]))
 contrasts['scaled_VH_vs_raw_VH']=dict(origin_difference_ev=envrows['scaled_VH']['origin_ev']-envrows['raw_VH']['origin_ev'],spectral_L1_0K=contrast(data[env,'raw_VH',0],data[env,'scaled_VH',0]),spectral_L1_300K=contrast(data[env,'raw_VH',300],data[env,'scaled_VH',300]))
 for scaling in ('raw','scaled'):
  for temp in (0,300):
   contrasts[scaling+'_VG_vs_VH']['origin_relative_shape_L1_'+str(temp)+'K']=contrast(data[env,scaling+'_VH',temp],data[env,scaling+'_VG',temp],envrows[scaling+'_VH']['origin_ev'],envrows[scaling+'_VG']['origin_ev'])
 for temp in (0,300):
  contrasts['scaled_VH_vs_raw_VH']['origin_relative_shape_L1_'+str(temp)+'K']=contrast(data[env,'raw_VH',temp],data[env,'scaled_VH',temp],envrows['raw_VH']['origin_ev'],envrows['scaled_VH']['origin_ev'])
 fm={state:[x for x in frequency_rows if x['environment']==env and x['state']==state] for state in ('S0','S1')}
 report['environments'][env]=dict(models=envrows,contrasts=contrasts,primitive_counts=factors['counts'],primitive_factor_range=[min(factors['factors']),max(factors['factors'])],frequency_change={st:dict(rms_cm=float(np.sqrt(np.mean([x['change_cm']**2 for x in rows]))),mean_overlap=float(np.mean([x['overlap'] for x in rows]))) for st,rows in fm.items()})
for name,rows in [('models',comparison_rows),('components',component_rows),('frequency_matches',frequency_rows)]:
 with (OUT/(name+'.csv')).open('w',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

plt.rcParams.update({'font.size':9})
for kind,models,title in [('coordinate_scaling',[('raw_VH','#1d4e89','Native VH'),('scaled_VH','#d55e00','FAST_XTB-scaled VH')],'Frozen coordinate-dependent curvature scaling'),('vh_vg',[('raw_VH','#1d4e89','VH: native final Hessian'),('raw_VG','#009e73','VG: initial curvature reused')],'Effect of the analytic excited-state Hessian')]:
 rows=3 if kind=='vh_vg' else 2
 fig,axes=plt.subplots(rows,2,figsize=(10,8.8 if rows==3 else 7),sharex=False,constrained_layout=True)
 for col,env in enumerate(('vacuum','water')):
  for row,temp in enumerate((0,0,300) if kind=='vh_vg' else (0,300)):
   ax=axes[row,col];relative=(kind=='vh_vg' and row>0)
   for tag,color,label in models:
    b=data[env,tag,temp];origin=report['environments'][env]['models'][tag]['origin_ev'] if relative else 0.
    ax.plot(b['wavenumbers_cm']/CM_EV-origin,b['density_au2_per_cm']*CM_EV,color=color,lw=1.3,label=label)
   ax.set(title=('Vacuum' if env=='vacuum' else 'ALPB water')+f', {temp} K'+(' (origin-relative)' if relative else ''),xlim=(-.15,1.1) if relative else (3.1,4.5));ax.grid(alpha=.18);ax.legend(fontsize=8)
   if col==0:ax.set_ylabel('Dipole-strength density (a.u.$^2$/eV)')
   ax.set_xlabel('Energy relative to calculated 0-0 origin (eV)' if relative else 'Photon energy (eV)')
 fig.suptitle('Pyrazine S$_0$ → S$_1$ (nπ*): '+title,fontsize=13)
 fig.savefig(OUT/(kind+'.pdf'));fig.savefig(OUT/(kind+'.png'),dpi=200)
fig,axes=plt.subplots(3,2,figsize=(10,8.8),sharex=True,constrained_layout=True)
for col,env in enumerate(('vacuum','water')):
 a=data[env,'raw_VH',0];b=data[env,'raw_VH',300];x=a['wavenumbers_cm']/CM_EV
 axes[0,col].plot(x,a['density_au2_per_cm']*CM_EV,color='black',label='FCHT, 0 K')
 axes[0,col].plot(x,a['component_densities_au2_per_cm_FC']*CM_EV,color='#1d4e89',ls=':',label='FC, 0 K')
 axes[0,col].plot(x,b['density_au2_per_cm']*CM_EV,color='#d55e00',ls='--',label='FCHT, 300 K')
 axes[0,col].set_title('Vacuum' if env=='vacuum' else 'ALPB water')
 for row,key in ((1,'HT'),(2,'interference')):
  for arr,color,style,label in ((a,'#1d4e89','-','0 K'),(b,'#d55e00','--','300 K')):
   axes[row,col].plot(x,arr['component_densities_au2_per_cm_'+key]*CM_EV,color=color,ls=style,label=label)
  axes[row,col].axhline(0,color='black',lw=.5);axes[row,col].set_title(key+' contribution')
 for row in range(3):
  axes[row,col].set_xlim(3.1,4.5);axes[row,col].grid(alpha=.18);axes[row,col].legend(fontsize=8)
  if col==0:axes[row,col].set_ylabel('Strength density (a.u.$^2$/eV)')
 axes[-1,col].set_xlabel('Photon energy (eV)')
fig.suptitle('Pyrazine native VH: FC, HT and signed interference',fontsize=13)
fig.savefig(OUT/'fc_ht_components.pdf');fig.savefig(OUT/'fc_ht_components.png',dpi=200)
models_all=[m for e in report['environments'].values() for m in e['models'].values()]
temps_all=[t for m in models_all for t in m['temperatures'].values()]
report['qualification']=dict(minimum_TI_captured_fraction=min(m['TI_captured_fraction'] for m in models_all),
 maximum_TI_omission_relative=max(m['TI_omission_relative'] for m in models_all),maximum_TI_TD_relative_L1=max(m['TI_TD_relative_L1'] for m in models_all),
 maximum_TD_step_halving_relative_L1=max(t['step_halving_relative_L1'] for t in temps_all),maximum_zero_time_error=max(t['zero_time_error'] for t in temps_all),
 maximum_component_closure=max(t['component_closure_max'] for t in temps_all),minimum_CSV_captured_strength=min(t['published_csv_captured_fraction'] for t in temps_all))
report['solvent_origin_shifts_ev']={tag:report['environments']['water']['models'][tag]['origin_ev']-report['environments']['vacuum']['models'][tag]['origin_ev'] for tag in ('raw_VH','scaled_VH','raw_VG','scaled_VG')}
report['qualified']=all(m['qualified'] for e in report['environments'].values() for m in e['models'].values())
(OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
print('Qualified:',report['qualified']);print(json.dumps({env:dict(contrasts=e['contrasts'],frequency_change=e['frequency_change']) for env,e in report['environments'].items()},indent=2))
assert report['qualified'],'Qualification failed'
