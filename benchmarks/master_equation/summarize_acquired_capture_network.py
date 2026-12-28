"""Summarize a finite acquired-entrance population study and its controls."""
import argparse,json,hashlib,re,socket
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);p.add_argument('--host',required=True);a=p.parse_args()
    if socket.getfqdn().lower()!=a.host.lower():raise ValueError('verified remote compute host required')
    root=a.directory;plan=json.loads((root/'plan.json').read_text());results={};cost={}
    for spec in plan['cases']:
        folder=root/spec['name'];results[spec['name']]=json.loads((folder/'result.json').read_text());cost[spec['name']]=json.loads((folder/'execution.json').read_text())
    nominal=results['nominal']['rows'];names=['H2O+CH2OH','H2O+CH3O']
    def row(rows,t,pressure):return next(r for r in rows if(r['temperature_K'],r['pressure_Pa'])==(t,pressure))
    controls={name:{channel:max(abs(r['rates_cm3_molecule_s'][channel]/row(nominal,r['temperature_K'],r['pressure_Pa'])['rates_cm3_molecule_s'][channel]-1)for r in result['rows'])for channel in names}for name,result in results.items()if name!='nominal'}
    boundary={channel:max(abs(r['rates_cm3_molecule_s'][channel]-row(results['boundary20_p12']['rows'],r['temperature_K'],r['pressure_Pa'])['rates_cm3_molecule_s'][channel])/r['rates_cm3_molecule_s'][channel]for r in results['boundary25']['rows'])for channel in names}
    pressure_change={channel:max(abs(row(nominal,t,1e6)['rates_cm3_molecule_s'][channel]/row(nominal,t,0.)['rates_cm3_molecule_s'][channel]-1)for t in plan['cases'][0]['temperatures'])for channel in names}
    # Independent P=0 branching algebra on the entire common state measure.
    from matrix_kinetics.master_equation.states import StateMeasure,association_from_shared_crp
    from matrix_kinetics.master_equation.molecular_inputs import ResolvedMicrocanonicalFlux
    from matrix_kinetics.master_equation.capture_matching import match_statistical_capture
    req=json.loads((root/'nominal/request.json').read_text());w=req['wells'][0]
    states=StateMeasure(w['well'],w['energy_cm'],w['width_cm'],w['log_counts'],req['energy_reference'],tuple(w['included_sectors']),w['J'])
    def flux(values):return ResolvedMicrocanonicalFlux(states.energy_cm,states.j,np.asarray(values),states.reference,states.sectors,{})
    effective,closure=match_statistical_capture(flux(req['capture']['crp']),{c['name']:flux(c['crp'])for c in req['product_channels']});zero=[]
    for i,t in enumerate(req['temperatures_K']):
        expected={name:association_from_shared_crp(states,f.crp,t,reactant_log_partition_per_cm3=req['capture']['reactant_log_partition_per_cm3'][i])[0]for name,f in effective.items()}
        zero.append(dict(T=t,relative_error=max(abs(expected[name]/row(nominal,t,0.)['rates_cm3_molecule_s'][name]-1)for name in names)))
    comparison=root/'same_operator_comparison';same={}
    for owner in ['direct_sum','full_operator']:
        suffix='_controlled'if(comparison/(owner+'_controlled_result.json')).exists()else''
        d=json.loads((comparison/(owner+suffix+'_result.json')).read_text())['rows'][0];text=(comparison/(owner+suffix+'.log')).read_text();peak=re.search(r'(\d+)\s+maximum resident set size',text);elapsed=re.search(r'([0-9.]+) real\s+([0-9.]+) user\s+([0-9.]+) sys',text)
        same[owner]=dict(row=d,thread_controls='OMP/OpenBLAS/MKL/Accelerate=1'if suffix else'requested owner thread limit',peak_process_MiB=int(peak[1])/1024**2 if peak else None,whole_process_seconds=float(elapsed[1])if elapsed else None)
    same['maximum_relative_product_difference']=max(abs(same['direct_sum']['row']['rates_cm3_molecule_s'][name]/same['full_operator']['row']['rates_cm3_molecule_s'][name]-1)for name in names)
    summary=dict(schema='matrix.bane.acquired_network_summary.v1',potential_id=plan['potential_id'],bath=plan['bath'],nominal_rows=nominal,
        case_controls_relative=controls,equal_quadrature_boundary_relative=boundary,pressure_change_0_to_10bar_relative=pressure_change,
        maximum_stationary_relative_residual=max(r['stationary_relative_residual']for d in results.values()for r in d['rows']),
        maximum_flux_closure=max(r['flux_closure']for d in results.values()for r in d['rows']),zero_pressure_branching_checks=zero,
        same_operator_comparison=same,cost=cost,new_electronic_jobs=0,number_of_temperature_pressure_conditions=sum(len(d['rows'])for d in results.values()),
        source_sha256={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest()for f in sorted(root.glob('*/request.json'))})
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(7,2.8),layout='constrained');t=np.array(req['temperatures_K']);rs=[row(nominal,v,1e5)for v in t]
    for label,marker,color in [(names[0],'o','#1b6479'),(names[1],'s','#aa5b2c')]:axes[0].plot(t,[r['rates_cm3_molecule_s'][label]*1e12 for r in rs],marker+'-',label=(r'$\mathrm{H_2O+CH_2OH}$'if label==names[0]else r'$\mathrm{H_2O+CH_3O}$'),color=color)
    axes[0].set(xlabel=r'$T$ / K',ylabel=r'$k_p$ / $10^{-12}$ cm$^3$ molecule$^{-1}$ s$^{-1}$');axes[0].legend(frameon=False,fontsize=8,loc='upper left',bbox_to_anchor=(.04,.85));axes[0].text(.03,.94,'(a)',transform=axes[0].transAxes)
    reactive=np.array([sum(r['rates_cm3_molecule_s'][name]for name in names)/r['capture_rate_cm3_molecule_s']*100 for r in rs]);axes[1].plot(t,reactive,'o-',color='#1b6479');axes[1].set(xlabel=r'$T$ / K',ylabel='Product yield per captured pair / %');axes[1].text(.03,.94,'(b)',transform=axes[1].transAxes)
    fig.savefig(root/'acquired_network_products.pdf');fig.savefig(root/'acquired_network_products.png',dpi=180)
    print(json.dumps({k:v for k,v in summary.items()if k not in ['nominal_rows','cost','source_sha256','same_operator_comparison']},indent=2))


if __name__=='__main__':main()
