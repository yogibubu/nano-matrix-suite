"""AH versus VH spectra, verified symmetry assignments and numerical controls."""
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).parent;P=O.parent/'tda_vh_comparisons_20261022/vacuum';cm_ev=8065.54393734921
s=json.loads((O/'summary.json').read_text());a=json.loads((O/'AH_summary.json').read_text());checks=json.loads((O/'independent_curvature.json').read_text());m=np.load(O/'AH_model.npz');v=np.load(P/'raw_VH/model.npz');qual={};rows=[]
def contrast(x,y,xx,yy):
 grid=np.arange(min(x[0],xx[0]),max(x[-1],xx[-1]),2.);u=np.interp(grid,x,y,left=0,right=0);w=np.interp(grid,xx,yy,left=0,right=0);return float(sum(abs(u-w))/sum(u))
for temp in (0,300):
 fine=np.load(O/f'AH_TD_{temp}K_fine.npz');base=np.load(O/f'AH_TD_{temp}K_base.npz');meta=json.loads((O/f'AH_TD_{temp}K_fine.json').read_text());d=meta['diagnostics'];rule=d['zero_time_sum_rule']['total'];x=fine['wavenumbers_cm'];y=fine['density_au2_per_cm'];dx=x[1]-x[0];components=[fine['component_densities_au2_per_cm_'+k] for k in ('FC','HT','interference')];vh=np.load(P/f'raw_VH/TD_{temp}K_fine.npz')
 qual[str(temp)]=dict(step_halving_L1=contrast(x,y,base['wavenumbers_cm'],base['density_au2_per_cm']),time_window_converged=d['time_window_converged'],zero_time_error=d['zero_time_error'],component_closure=float(max(abs(y-sum(components)))),HT_percent=float(sum(components[1])*dx/rule*100),absolute_interference_percent=float(sum(abs(components[2]))*dx/rule*100),VH_AH_absolute_L1=contrast(x,y,vh['wavenumbers_cm'],vh['density_au2_per_cm']),VH_AH_origin_relative_L1=contrast(x-float(m['origin_cm']),y,vh['wavenumbers_cm']-float(v['origin_cm']),vh['density_au2_per_cm']))
 mask=(x/cm_ev>2.5)&(x/cm_ev<5.5);np.savetxt(O/f'AH_spectrum_{temp}K.csv',np.c_[x[mask]/cm_ev,y[mask]*cm_ev,*[c[mask]*cm_ev for c in components]],delimiter=',',header='energy_eV,FCHT_per_eV,FC_per_eV,HT_per_eV,interference_per_eV',comments='')
ti=np.load(O/'AH_TI_0K.npz');meta=json.loads((O/'AH_TI_0K.json').read_text())['diagnostics'];freq=ti['line_columns_wavenumber_cm'];strength=ti['line_columns_weighted_strength_au2'];q=ti['line_columns_final_quanta'];td=np.load(O/'AH_TD_0K_fine.npz');x=td['wavenumbers_cm'];reconstructed=np.zeros_like(x)
for center,weight in zip(freq,strength):
 lo=np.searchsorted(x,center-720);hi=np.searchsorted(x,center+720);reconstructed[lo:hi]+=weight*np.exp(-.5*((x[lo:hi]-center)/80.)**2)/(80*np.sqrt(2*np.pi))
rule=meta['strength_sum_rule']['total'];qualification=dict(thermal=qual,TI_captured_fraction=meta['captured_fraction'],TI_converged=meta['converged'],TI_TD_L1=float(sum(abs(td['density_au2_per_cm']-reconstructed))*(x[1]-x[0])/rule),TI_omission_bound=float(meta['omitted_strength_bound_au2']/rule),curvature_checks=checks)
for j in np.argsort(strength)[::-1][:30]:
 label='+'.join((str(int(n))+'x' if n>1 else '')+'m'+str(k+1) for k,n in enumerate(q[j]) if n) or '0-0';rows.append(dict(assignment=label,offset_cm=float(freq[j]-m['origin_cm']),strength_percent=float(strength[j]/rule*100)))
with (O/'AH_bands.csv').open('w',newline='') as stream:
 w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
qualification['passed']=bool(checks['passed'] and meta['converged'] and qualification['TI_TD_L1']<qualification['TI_omission_bound']+1e-7 and all(t['time_window_converged'] and t['step_halving_L1']<1e-6 for t in qual.values()))
report=dict(stationary=s['stationary'],positive_modes=s['positive_modes'],AH=a,modes=s['modes'],qualification=qualification,origin_error_ev=a['origin_ev']-30876/cm_ev,origin_AH_minus_VH_meV=(a['origin_ev']-float(v['origin_cm'])/cm_ev)*1000,scope='AH is the experimental comparison; VH remains a frozen local sensitivity model. b1g=10a verified by rank-one symmetry projector and motion; two b2g branches reported by rank without a unique experimental 4/5 label.')
(O/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
plt.rcParams.update({'font.size':9});fig,ax=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
for row,temp in enumerate((0,300)):
 for tag,color in [('VH','#1d4e89'),('AH','#d55e00')]:
  if tag=='VH':z=np.load(P/f'raw_VH/TD_{temp}K_fine.npz');origin=float(v['origin_cm'])
  else:z=np.load(O/f'AH_TD_{temp}K_fine.npz');origin=float(m['origin_cm'])
  ax[row,0].plot(z['wavenumbers_cm']/cm_ev,z['density_au2_per_cm']*cm_ev,label=tag,color=color);ax[row,1].plot(z['wavenumbers_cm']-origin,z['density_au2_per_cm'],label=tag,color=color)
 ax[row,0].set(xlim=(3.25,3.85),xlabel='Photon energy (eV)',ylabel='Strength density (a.u. / eV)',title=f'Vacuum / {temp} K, frozen energy offset');ax[row,1].set(xlim=(-150,1800),xlabel='Energy above calculated origin (cm$^{-1}$)',ylabel='Strength density (a.u. / cm$^{-1}$)',title=f'{temp} K / origin-relative diagnostic')
 ax[row,0].legend();ax[row,1].legend()
fig.savefig(O/'AH_VH.pdf');fig.savefig(O/'AH_VH.png',dpi=160)
print(json.dumps(report,indent=2))
assert qualification['passed']
