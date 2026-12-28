"""Summarize qualified NH2/HBr outer capture and N2 population calculations."""
from pathlib import Path
import json,hashlib,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


def report(folder):
    capture=json.loads((folder/'capture_EJ_summary_p12.json').read_text())
    coarse=json.loads((folder/'capture_EJ_summary_p10.json').read_text())
    pressure=json.loads((folder/'pressure_results.json').read_text())
    rows=pressure['temperature_pressure_rows'];checks=pressure['checks']
    base=[r for r in rows if r['kind']=='baseline']
    def baseline(T,P):return next(r for r in base if r['T_K']==T and r['P_atm']==P)
    refined=[r for r in rows if r['kind']=='grain' and r['step_cm']==6.25]
    grid_change=max(abs(r['eventual_products_cm3_s']/baseline(r['T_K'],r['P_atm'])['eventual_products_cm3_s']-1) for r in refined)
    ceiling_change=max(abs(r['eventual_products_cm3_s']/baseline(r['T_K'],r['P_atm'])['eventual_products_cm3_s']-1) for r in rows if r['kind']=='ceiling')
    convergence=max(abs(np.array(capture['results']['anisotropic']['rates'])/np.array(coarse['results']['anisotropic']['rates'])-1))
    uncertainty=max(2*np.array(capture['results']['anisotropic']['standard_error'])/np.array(capture['results']['anisotropic']['rates']))
    control=np.array([4.74429354958277e-10*(T/200.)**(1/6) for T in capture['temperatures_K']])
    isotropic_error=max(abs(np.array(capture['results']['isotropic']['rates'])/control-1))
    formal=[]
    for check in checks:
        if check['kind']=='fast-bath':
            value=next(r for r in rows if r['kind']=='fast-bath' and r['T_K']==check['T_K'] and r['P_atm']==1e7)
            formal.append(dict(T_K=check['T_K'],thermal_limit_cm3_s=check['thermal_population_limit_cm3_s'],
                recovered_cm3_s=value['eventual_products_cm3_s'],
                relative_error=value['eventual_products_cm3_s']/check['thermal_population_limit_cm3_s']-1,
                inner_flux_above_entrance_fraction=check['inner_flux_above_entrance_fraction']))
    conditions=dict(angular_refinement_below_one_percent=convergence<.01,
        angular_two_SE_below_half_percent=uncertainty<.005,
        isotropic_control_below_one_percent=isotropic_error<.01,
        energy_grain_refinement_below_one_percent=grid_change<.01,
        ceiling_change_below_one_per_million=ceiling_change<1e-6,
        flux_closure_below_1e_8=max(r['flux_closure'] for r in rows)<1e-8,
        stationary_residual_below_1e_8=max(r['population_residual'] for r in rows)<1e-8,
        formal_thermal_limit_below_one_per_mille=max(abs(r['relative_error']) for r in formal)<.001,
        finite_radius_boundary_below_one_in_ten_thousand=max(capture['results']['anisotropic']['boundary_thermal_fraction'])<1e-4,
        J_tail_above_240_below_one_in_ten_thousand=max(capture['results']['anisotropic']['j_tail_above_240_fraction'])<1e-4)
    conditions={key:bool(value) for key,value in conditions.items()}
    result=dict(schema='matrix.kinetics.nh3br.capture-pressure.qualification.v1',qualified=all(conditions.values()),
        criteria=conditions,temperatures_K=capture['temperatures_K'],capture_results=capture['results'],
        angular_refinement_relative_change=float(convergence),angular_maximum_two_SE_relative=float(uncertainty),
        isotropic_reference_relative_difference=float(isotropic_error),energy_grain_relative_change=float(grid_change),
        ceiling_relative_change=float(ceiling_change),baseline_rates=base,formal_limits=formal,
        maximum_stationary_residual=max(r['population_residual'] for r in rows),
        maximum_flux_closure=max(r['flux_closure'] for r in rows),bath_sensitivity=[r for r in rows if r['kind']=='bath'],
        source_dois=['10.1021/acs.jpca.6c06491','10.5281/zenodo.23302402'],
        electronic_calculations=0,VRC='mechanical E,J resolved; microvariational surface selection before angular-momentum sum',
        master_equation='energy-grained, angular momenta statistically integrated; CP with return and absorbing inner-saddle product channel',
        pressure_model='declared N2 hard-sphere / exponential-down sensitivity model, not empirically calibrated',
        source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [folder/'outer_EJ_anisotropic_balanced_p12.npz',folder/'outer_EJ_isotropic_balanced_p12.npz',folder/'pressure_results.json']})
    (folder/'qualification_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['qualified']:raise RuntimeError(str(conditions))
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    T=np.array(capture['temperatures_K']);iso=capture['results']['isotropic'];ani=capture['results']['anisotropic']
    fig,ax=plt.subplots(1,2,figsize=(7.3,2.9),layout='constrained')
    ax[0].plot(T,control/1e-10,'k--',label='Isotropic analytical')
    ax[0].errorbar(T,np.array(iso['rates'])/1e-10,yerr=2*np.array(iso['standard_error'])/1e-10,fmt='o-',color='#54778d',ms=4,label='Isotropic VRC')
    ax[0].errorbar(T,np.array(ani['rates'])/1e-10,yerr=2*np.array(ani['standard_error'])/1e-10,fmt='s-',color='#b75323',ms=4,label='Dipoles + induction')
    ax[0].set(xlabel='Temperature / K',ylabel=r'$k_{\rm cap}$ / $10^{-10}$ cm$^3$ molecule$^{-1}$ s$^{-1}$')
    ax[0].legend(fontsize=7,frameon=False,loc='upper left')
    z=np.load(folder/'outer_EJ_anisotropic_balanced_p12.npz');E=z['energy_cm'];J=z['J'];crp=z['resolved_crp']
    maskE=E<=3000;maskJ=J<=160
    values=np.ma.masked_less_equal(crp[np.ix_(maskJ,maskE)],0)
    im=ax[1].pcolormesh(E[maskE],J[maskJ],values,norm=LogNorm(vmin=max(1.,float(values.min())),vmax=float(values.max())),cmap='viridis',shading='auto',rasterized=True)
    ax[1].set(xlabel=r'Rigid-fragment energy / cm$^{-1}$',ylabel=r'Angular-momentum shell $J$')
    cb=fig.colorbar(im,ax=ax[1],pad=.02);cb.set_label(r'Variational state sum $N(E,J)$',fontsize=8)
    for index,a in enumerate(ax):a.set_title('('+chr(97+index)+')',loc='left',fontsize=9);a.tick_params(labelsize=8)
    fig.savefig(folder/'nh3_br_angular_capture.pdf');fig.savefig(folder/'nh3_br_angular_capture.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(7.3,2.8),layout='constrained')
    colors=['#24679c','#b75323','#38865b','#775496']
    for color,temp in zip(colors,T):
        selected=sorted([r for r in base if r['T_K']==temp and r['P_atm']>0],key=lambda r:r['P_atm'])
        ax[0].semilogx([r['P_atm'] for r in selected],[r['eventual_products_cm3_s']/baseline(temp,0)['eventual_products_cm3_s'] for r in selected],'-o',color=color,ms=3,label=f'{temp:g} K')
    ax[0].set(xlabel=r'N$_2$ pressure / atm',ylabel=r'$k_{\rm prod}(P)/k_{\rm prod}(0)$');ax[0].legend(fontsize=7,frameon=False,loc='upper left')
    reference=json.loads((folder.parent/'results.json').read_text())['rows']
    scalar=[next(r for r in reference if r['energetics']=='CCSD(T)/CBS +ZPE' and r['temperature_K']==temp)['product_cm3_molecule_s'] for temp in T]
    ax[1].semilogy(T,scalar,'k--o',ms=3,label='Thermal two-stage reference')
    ax[1].semilogy(T,[baseline(temp,0)['eventual_products_cm3_s'] for temp in T],'-s',color='#24679c',ms=4,label='Energy-resolved, zero pressure')
    ax[1].semilogy(T,[baseline(temp,10)['eventual_products_cm3_s'] for temp in T],':^',color='#b75323',ms=4,label=r'Energy-resolved, 10 atm N$_2$')
    ax[1].set(xlabel='Temperature / K',ylabel=r'$k_{\rm prod}$ / cm$^3$ molecule$^{-1}$ s$^{-1}$')
    ax[1].legend(fontsize=6.7,frameon=False,loc='upper right')
    for index,a in enumerate(ax):a.set_title('('+chr(97+index)+')',loc='left',fontsize=9);a.tick_params(labelsize=8)
    fig.savefig(folder/'nh3_br_pressure.pdf');fig.savefig(folder/'nh3_br_pressure.png',dpi=170);plt.close(fig)
    print(json.dumps({key:value for key,value in result.items() if key in ['qualified','criteria','angular_refinement_relative_change','energy_grain_relative_change']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);args=parser.parse_args();report(args.folder)
