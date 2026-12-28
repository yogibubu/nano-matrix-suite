"""Report conditional PES sensitivity and an unfitted experimental comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('profile','capture-center','network-center','network-fine','experiment','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--host',required=True)
    p.add_argument('--network-subdirectory')
    a=p.parse_args()
    if socket.getfqdn().lower()!=a.host.lower():raise ValueError('verified remote compute host required')
    def read(path):return json.loads(path.read_text())
    profile=read(a.profile/'profile.json')
    if not profile['all_members_pass']:raise ValueError('unaccepted profile')
    center=read(a.capture_center/'result.json')
    temperatures=center['temperatures_K']
    capture={name:read(a.profile/name/'capture.json') for name in ('minus','plus')}
    rates={'total':np.asarray(center['rates_cm3_molecule_s']),
        **{k:np.asarray(v['rates_cm3_molecule_s']) for k,v in center['channel_statistics'].items()}}
    if any(v['power']!=center['quadrature']['power'] for v in capture.values()):
        raise ValueError('compare the same quadrature resolution')
    cap_changes={key:max(float(abs(np.asarray((v['total'] if key=='total' else v['channels'][key])['mean'])/value-1).max())
        for v in capture.values()) for key,value in rates.items()}
    paired_precision={}
    for key,value in rates.items():
        base=np.asarray(center['replicate_rates'] if key=='total' else
            center['channel_statistics'][key]['replicate_rates_cm3_molecule_s'])
        paired_precision[key]=max(float((2*np.std(np.asarray((v['total'] if key=='total' else
            v['channels'][key])['replicate_rates'])-base,axis=0,ddof=1)/np.sqrt(len(base))/value).max())
            for v in capture.values())
    for member in capture.values():
        if not np.allclose(sum(np.asarray(v['mean']) for v in member['channels'].values()),member['total']['mean'],rtol=1e-11,atol=0):
            raise ValueError('profile channel fluxes fail closure')
    def rows(path):return read(path)['rows']
    baseline=rows(a.network_center/'result.json')
    fine=rows(a.network_fine/'result.json')
    def network_path(name):
        folder=a.profile/name
        return folder/a.network_subdirectory if a.network_subdirectory else folder
    network={name:rows(network_path(name)/'network.json') for name in ('minus','plus')}
    products=('H2O+CH2OH','H2O+CH3O')
    def lookup(items,t,pressure):return next(v for v in items if v['temperature_K']==t and v['pressure_Pa']==pressure)
    def metrics(row):
        r=row['rates_cm3_molecule_s'];total=sum(r[k] for k in products)
        return {'total_product':total,**{k:r[k] for k in products},'CH2OH_fraction':r[products[0]]/total}
    network_changes={key:max(abs(metrics(lookup(values,row['temperature_K'],row['pressure_Pa']))[key]/metrics(row)[key]-1)
        for values in network.values() for row in baseline) for key in metrics(baseline[0])}
    branching_pp=max(abs(metrics(lookup(values,row['temperature_K'],row['pressure_Pa']))['CH2OH_fraction']-
        metrics(row)['CH2OH_fraction'])*100 for values in network.values() for row in baseline)
    from matrix_kinetics.master_equation.capture_matching import match_statistical_capture
    from matrix_kinetics.master_equation.states import StateMeasure,association_from_shared_crp
    from matrix_kinetics.master_equation.molecular_inputs import ResolvedMicrocanonicalFlux
    p0error=0.
    for name,values in network.items():
        request=read(network_path(name)/'network_request.json');w=request['wells'][0]
        state=StateMeasure(w['well'],w['energy_cm'],w['width_cm'],w['log_counts'],
            request['energy_reference'],tuple(w['included_sectors']),w['J'])
        def micro(crp):return ResolvedMicrocanonicalFlux(state.energy_cm,state.j,np.asarray(crp),state.reference,state.sectors,{})
        effective,_=match_statistical_capture(micro(request['capture']['crp']),
            {v['name']:micro(v['crp']) for v in request['product_channels']})
        for t,logq in zip(request['temperatures_K'],request['capture']['reactant_log_partition_per_cm3']):
            for channel,flux in effective.items():
                rate=association_from_shared_crp(state,flux.crp,t,reactant_log_partition_per_cm3=logq)[0]
                p0error=max(p0error,abs(rate/lookup(values,t,0.)['rates_cm3_molecule_s'][channel]-1))
    empirical=read(a.experiment);fit=empirical['rate_fit'];comparisons=[]
    for t in (298.,500.):
        ref=fit['A']*(t/fit['T_reference_K'])**fit['n']*np.exp(-fit['Ea_J_mol']/(fit['R_J_mol_K']*t))
        calculated=metrics(lookup(fine,t,1e5))
        comparisons.append(dict(temperature_K=t,calculated=calculated,experimental_fit_rate=ref,
            relative_total_rate_error=calculated['total_product']/ref-1))
    branch=metrics(lookup(fine,298.,1e5))['CH2OH_fraction']
    report=dict(schema='matrix.bane.fit_profile_experimental_summary.v1',
        profile=profile,temperatures_K=temperatures,capture_center_rates=rates,
        capture_profile_max_relative_change=cap_changes,network_profile_max_relative_change=network_changes,
        capture_profile_difference_twice_standard_error_relative=paired_precision,
        maximum_CH2OH_branching_change_percentage_points=branching_pp,
        maximum_independent_zero_pressure_relative_error=p0error,
        maximum_network_flux_closure=max(v['flux_closure'] for values in network.values() for v in values),
        experimental_rate_comparison=comparisons,
        experimental_branching_comparison=[dict(source=v,calculated_temperature_K=298.,calculated_CH2OH_fraction=branch,
            difference_percentage_points=100*(branch-v['CH2OH_fraction'])) for v in empirical['branching']],
        experimental_data_used_for_fitting=False,new_electronic_jobs=0,
        interpretation='profile of the outer residual only; inner barriers, well statistics and electronic systematic errors are not varied',
        inputs_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in
            (a.profile/'profile.json',a.capture_center/'result.json',a.network_center/'result.json',
             a.network_fine/'result.json',a.experiment)})
    if 'evaluated_reference' in empirical:
        evaluated=empirical['evaluated_reference'];value=metrics(lookup(fine,evaluated['temperature_K'],1e5))
        report['evaluated_rate_comparison']=dict(reference=evaluated,calculated=value,
            relative_total_rate_error=value['total_product']/evaluated['rate']-1)
    a.output.mkdir(exist_ok=True,parents=True)
    (a.output/'summary.json').write_text(json.dumps(report,indent=2,default=lambda x:x.tolist())+'\n')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(7,2.9),layout='constrained')
    t=np.array([200.,298.,500.]);total=[metrics(lookup(fine,v,1e5))['total_product']*1e12 for v in t]
    axes[0].plot(t,total,'o-',color='#1b6479',label='Calculated products')
    tref=np.linspace(293,500,120)
    exp=fit['A']*(tref/fit['T_reference_K'])**fit['n']*np.exp(-fit['Ea_J_mol']/(fit['R_J_mol_K']*tref))
    axes[0].plot(tref,exp*1e12,'--',color='#aa5b2c',label='Measured-rate fit')
    if 'evaluated_reference' in empirical:
        ref=empirical['evaluated_reference'];k=ref['rate']*1e12
        axes[0].errorbar([ref['temperature_K']],[k],
            yerr=[[k*(1-10**(-ref['delta_log10_rate']))],[k*(10**ref['delta_log10_rate']-1)]],
            fmt='D',capsize=3,color='#477b42',label='Evaluated 298 K')
    axes[0].set(xlabel=r'$T$ / K',ylabel=r'$k_{\mathrm{products}}$ / $10^{-12}$ cm$^3$ molecule$^{-1}$ s$^{-1}$')
    axes[0].legend(frameon=False,loc='upper left',bbox_to_anchor=(0,.88),fontsize=8)
    axes[1].errorbar([0],branch*100,fmt='o',color='#1b6479')
    axes[1].errorbar([1,2],[100*v['CH2OH_fraction'] for v in empirical['branching']],
        yerr=[100*v['reported_uncertainty'] for v in empirical['branching']],fmt='s',capsize=4,color='#aa5b2c')
    axes[1].set(xticks=[0,1,2],xticklabels=['Calculated\n298 K','Isotope yield\n298 K','Prompt HO$_2$\n295 K'],
        ylabel=r'CH$_2$OH product fraction / %',ylim=(60,102),xlim=(-.5,2.5))
    for ax,label in zip(axes,('(a)','(b)')):ax.text(.03,.95,label,transform=ax.transAxes)
    fig.savefig(a.output/'methanol_experiment.pdf');fig.savefig(a.output/'methanol_experiment.png',dpi=180)
    print(json.dumps({k:report[k] for k in ('capture_profile_max_relative_change','network_profile_max_relative_change',
        'maximum_CH2OH_branching_change_percentage_points','experimental_rate_comparison')},default=lambda x:x.tolist()),flush=True)


if __name__=='__main__':main()
