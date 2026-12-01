"""Numerical qualification and spectrum for the predeclared pyrazine S1 root."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).parent;CM_EV=8065.54393734921
report=dict(molecule='pyrazine',transition='S0 -> S1 n-pi*',environments={},
    selection=json.loads((OUT/'pyrazine/selection.json').read_text()),
    energy_calibration='common fixed n-pi* endpoint from previous fit, added to final spectrum only; no corrected potential derivative claim',
    scope='24-mode single-state local VH-FCHT; numerical qualification, not experimental validation or coupled-state dynamics')
fig,axes=plt.subplots(2,1,figsize=(9,7.5),sharex=True,constrained_layout=True)
limits=[]
for env,color,label in [('vacuum','#1d4e89','Vacuum'),('water','#d55e00','ALPB water')]:
 d=OUT/'pyrazine'/env;m=np.load(d/'model.npz');el=np.load(d/'root_1.npz')
 td=json.loads((d/'TD_0K_fine.json').read_text());ti=json.loads((d/'TI_0K.json').read_text());lines=np.load(d/'TI_0K.npz')
 verification=json.loads((d/'independent_energy_curvature.json').read_text());cal=json.loads((d/'calibration.json').read_text())
 w=lines['line_columns_wavenumber_cm'];s=lines['line_columns_weighted_strength_au2']
 row=dict(raw_vertical_ev=float(el['gap_hartree']*27.211386245988),posterior_offset_ev=cal['posterior_spectrum_offset_ev'],
    displayed_vertical_ev=float(el['gap_hartree']*27.211386245988+cal['posterior_spectrum_offset_ev']),
    origin_00_ev=float(m['origin']/CM_EV),raw_origin_ev=cal['raw_origin_cm']/CM_EV,
    positive_final_modes=int(sum(np.linalg.eigvalsh(el['F1'])>0)),total_modes=len(m['wi']),
    initial_frequencies_cm=m['wi'].tolist(),final_frequencies_cm=m['wf'].tolist(),
    initial_frequency_range_cm=[float(min(m['wi'])),float(max(m['wi']))],
    final_frequency_range_cm=[float(min(m['wf'])),float(max(m['wf']))],
    mode_map_orthogonality_error=float(np.linalg.norm(m['J'].T@m['J']-np.eye(len(m['J'])))),
    offdiagonal_mode_map_norm=float(np.linalg.norm(m['J']-np.diag(np.diag(m['J'])))),
    relative_force_field_change=float(np.linalg.norm(el['F1']-el['F0'])/np.linalg.norm(el['F0'])),
    TI_captured_fraction=ti['diagnostics']['captured_fraction'],TI_converged=ti['diagnostics']['converged'],
    TI_transitions=ti['diagnostics']['evaluated_transitions'],energy_FD_passed=verification['passed'],
    energy_FD_max_fine_error=max(r['absolute_error'] for r in verification['curvatures'] if r['step_bohr']==.0015),TD={})
 np.savetxt(d/'normal_frequencies.csv',np.c_[m['wi'],m['wf']],delimiter=',',header='sorted_initial_cm,sorted_final_cm_not_a_mode_assignment',comments='')
 np.savetxt(d/'duschinsky.csv',m['J'],delimiter=',',header='rows_final_columns_initial',comments='')
 np.savetxt(d/'lines_0K.csv',np.c_[w,w/CM_EV,s],delimiter=',',header='wavenumber_cm,energy_eV,weighted_strength_au2',comments='')
 for k,temp in enumerate((0,300)):
    a=np.load(d/f'TD_{temp}K_base.npz');b=np.load(d/f'TD_{temp}K_fine.npz');meta=json.loads((d/f'TD_{temp}K_fine.json').read_text())
    axis=b['wavenumbers_cm'];density=b['density_au2_per_cm'];dx=axis[1]-axis[0];rule=meta['diagnostics']['zero_time_sum_rule']['total']
    common=(axis>=a['wavenumbers_cm'][0])&(axis<=a['wavenumbers_cm'][-1]);coarse=np.interp(axis[common],a['wavenumbers_cm'],a['density_au2_per_cm'])
    error=float(np.sum(abs(coarse-density[common]))*dx/rule)
    diag=meta['diagnostics'];row['TD'][str(temp)]=dict(step_halving_relative_L1=error,
       zero_time_error=diag['zero_time_error'],sum_rule=diag['zero_time_sum_rule'],
       time_window_converged=diag['time_window_converged'],negative_density_area_au2=diag['negative_density_area_au2'])
    if temp==0:
       exact=np.zeros_like(axis)
       # Bound memory independently of the adaptive TI transition count.
       for x,strength in zip(w,s):
          lo=np.searchsorted(axis,x-9*80.);hi=np.searchsorted(axis,x+9*80.)
          exact[lo:hi]+=strength*np.exp(-.5*((axis[lo:hi]-x)/80.)**2)/(80*np.sqrt(2*np.pi))
       row['TI_TD_relative_L1']=float(np.sum(abs(exact-density))*dx/rule)
       row['TI_omission_bound_relative']=float(ti['diagnostics']['omitted_strength_bound_au2']/rule)
       axes[k].plot(axis/CM_EV,exact*CM_EV,color=color,ls=':',lw=.8)
    np.savetxt(d/f'spectrum_{temp}K.csv',np.c_[axis,axis/CM_EV,density*CM_EV,
       b['component_densities_au2_per_cm_FC']*CM_EV,b['component_densities_au2_per_cm_HT']*CM_EV,
       b['component_densities_au2_per_cm_interference']*CM_EV],delimiter=',',
       header='wavenumber_cm,energy_eV,FCHT_strength_per_eV,FC_strength_per_eV,HT_strength_per_eV,interference_per_eV',comments='')
    axes[k].plot(axis/CM_EV,density*CM_EV,color=color,label=label,lw=1.4)
    positive=np.maximum(density,0);cdf=np.cumsum(positive);cdf/=cdf[-1]
    limits.append((axis[np.searchsorted(cdf,.0001)]/CM_EV,axis[np.searchsorted(cdf,.9999)]/CM_EV))
    axes[k].set(title=f'{temp} K',ylabel='Dipole-strength density (a.u.$^2$/eV)');axes[k].grid(alpha=.18);axes[k].legend(fontsize=9)
 row['qualified']=bool(row['positive_final_modes']==24 and row['energy_FD_passed'] and row['TI_converged'] and
    row['TI_TD_relative_L1']<=row['TI_omission_bound_relative']+1e-6 and
    all(x['step_halving_relative_L1']<1e-6 and x['time_window_converged'] for x in row['TD'].values()))
 report['environments'][env]=row
left=min(x[0] for x in limits)-.03;right=max(x[1] for x in limits)+.03
for ax in axes:ax.set_xlim(left,right)
axes[-1].set_xlabel('Photon energy (eV)')
fig.suptitle('Pyrazine S$_0$ → S$_1$ (nπ*): full 24-mode analytic VH-FCHT',fontsize=14)
axes[0].text(.98,.95,'24 positive final curvatures in both media\nTI (dotted) and TD (solid), 0 K\nGaussian sigma = 80 cm$^{-1}$',transform=axes[0].transAxes,ha='right',va='top',fontsize=9)
axes[1].text(.98,.95,'Common a posteriori energy offset: +6.545664 eV\nNative analytic gradients and Hessians',transform=axes[1].transAxes,ha='right',va='top',fontsize=9)
fig.savefig(OUT/'pyrazine_VH_vacuum_water.pdf');fig.savefig(OUT/'pyrazine_VH_vacuum_water.png',dpi=200)
report['origin_solvent_shift_ev']=report['environments']['water']['origin_00_ev']-report['environments']['vacuum']['origin_00_ev']
report['qualified']=all(r['qualified'] for r in report['environments'].values())
(OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
assert report['qualified'],'Numerical qualification failed'
