"""Summarize retained complete-field flux controls without changing the PES."""
import argparse,json,socket,hashlib
from pathlib import Path
from dataclasses import replace
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);p.add_argument('--host',required=True);a=p.parse_args()
    if socket.getfqdn().lower()!=a.host.lower():raise ValueError('verified compute host required')
    from matrix_architect.capture_protocol import load_qualified_capture_field
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_kinetics import compile_oracle_smith_surfaces
    from matrix_kinetics.vrc_resolved import ResolvedSurfaceFlux,thermal_resolved_statistics
    folder=a.directory
    def read(name):return json.loads((folder/name/'result.json').read_text())
    fine=read('resolved14');coarse=read('resolved12');canonical=read('canonical');tail=read('tail');fixed=read('fixed_measure')
    request=json.loads((folder/'resolved14_request.json').read_text());field,q=load_qualified_capture_field(request['model'],request['qualification'])
    b=compile_oracle_smith_surfaces(read_oracle_sonic_contract(request['coordinate_file']),read_gic_definition_from_xyzin(request['coordinate_file']),request['masses_amu'],request['radii_angstrom'])
    z=np.load(folder/'resolved14/resolved.npz');v=ResolvedSurfaceFlux(z['energy_cm'],z['j'],z['crp'],z['standard_error'],fine['reference'],fine['provenance'],z['replicate_crp'],z['replicate_contact_crp'])
    def stats(value):return thermal_resolved_statistics(value,*b.fragments,request['temperatures_kelvin'])['mean']
    rates=np.array(fine['rates_cm3_molecule_s']);se=np.array(fine['standard_error']);level=abs(rates-coarse['rates_cm3_molecule_s'])/rates
    grid=abs(stats(replace(v,energy_cm=v.energy_cm[::2],crp=v.crp[:,::2],replicate_crp=v.replicate_crp[:,:,::2]))-rates)/rates
    mask=v.energy_cm<=10000;cutoff=abs(stats(replace(v,energy_cm=v.energy_cm[mask],crp=v.crp[:,mask],replicate_crp=v.replicate_crp[:,:,mask]))-rates)/rates
    tail_upper=(np.array(tail['rates_cm3_molecule_s'])+2*np.array(tail['standard_error']))/rates
    tj=np.load(folder/'tail/resolved.npz');fixedcanonical=json.loads((folder/'fixed_canonical.json').read_text())
    measure=abs(np.array(fixed['rates_cm3_molecule_s'])-fixedcanonical['rates_cm3_molecule_s'])/np.array(fixedcanonical['rates_cm3_molecule_s'])
    fractions={k:(np.array(value)/rates).tolist()for k,value in fine['surface_thermal_contributions'].items()}
    contacts=[np.array(v['mean'])/rates for v in fine['contact_statistics']]
    boundaries=[dict(lower_radius_angstrom=min(d['candidate_distances_angstrom']),rates_cm3_molecule_s=d['rates_cm3_molecule_s'],standard_error=d['standard_error'])for d in [coarse,read('boundary2.25'),read('boundary2.5')]]
    handoff=json.loads((folder/'boundary_handoff.json').read_text());rows=[r for r in handoff['rows']if r['upper_energy_cm']==11980.]
    product_names=[k for k in rows[0]['rates_cm3_molecule_s']if k!='capture']
    product_change={name:(np.ptp([r['rates_cm3_molecule_s'][name]for r in rows],axis=0)/np.array(rows[-1]['rates_cm3_molecule_s'][name])).tolist()for name in product_names}
    cutoff_change={}
    for name in product_names:
        cutoff_change[name]=max(float(np.max(abs(np.array(r['rates_cm3_molecule_s'][name])-next(np.array(t['rates_cm3_molecule_s'][name])for t in rows if t['lower_radius_angstrom']==r['lower_radius_angstrom']))/next(np.array(t['rates_cm3_molecule_s'][name])for t in rows if t['lower_radius_angstrom']==r['lower_radius_angstrom'])))for r in handoff['rows']if r['upper_energy_cm']==9000.)
    summary=dict(schema='matrix.bane.capture_closure_summary.v1',potential_id=field.potential_id,field_qualification=q['physical_field_qualified'],statistics=q['statistics'],temperatures_K=request['temperatures_kelvin'],rates_cm3_molecule_s=rates.tolist(),twice_standard_error=(2*se).tolist(),canonical_cm3_molecule_s=canonical['rates_cm3_molecule_s'],canonical_selected_radii_angstrom=[request['radii_angstrom'][i]for i in canonical['selected_indices']],contact_fractions=contacts,surface_thermal_fractions=fractions,refinement_relative=level,energy_grid_relative=grid,energy_cutoff_relative=cutoff,high_J_upper_relative=tail_upper,tail_last_shell_zero=bool(np.all(tj['crp'][-1]==0)),fixed_measure_relative=measure,empirical_indicator_relative=2*se/rates+level+grid+cutoff+tail_upper,boundary_comparison=boundaries,statistical_product_boundary_relative=product_change,statistical_product_cutoff_relative=cutoff_change,maximum_flux_closure=max(r['maximum_relative_flux_closure']for r in handoff['rows']),scope='rigid-fragment entrance on the finite 2--24 angstrom surface family; not a global radial minimum or product-formation rate',new_electronic_jobs=0)
    def default(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    summary['inputs_sha256']={str(f.relative_to(folder)):hashlib.sha256(f.read_bytes()).hexdigest()for f in [folder/'resolved14/resolved.npz',folder/'resolved14/result.json',folder/'resolved12/result.json',folder/'canonical/result.json',folder/'tail/result.json',folder/'fixed_measure/result.json',folder/'boundary_handoff.json']}
    (folder/'summary.json').write_text(json.dumps(summary,indent=2,default=default)+'\n')
    np.savez_compressed(folder/'flux_curve.npz',energy_cm=v.energy_cm,state_sum=v.crp.sum(0))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(7.,2.8),layout='constrained')
    good=v.energy_cm>0;axes[0].semilogy(v.energy_cm[good],v.crp.sum(0)[good],color='#1b6479');axes[0].set(xlabel=r'$E$ / cm$^{-1}$',ylabel=r'$\sum_J N(E,J)$',xlim=(0,10000));axes[0].text(.04,.93,'(a)',transform=axes[0].transAxes)
    t=np.array(request['temperatures_kelvin']);axes[1].plot(t,np.array(canonical['rates_cm3_molecule_s'])*1e9,'o--',color='#a85b27',label='Canonical positive flux');axes[1].errorbar(t,rates*1e9,yerr=2*se*1e9,fmt='s-',color='#1b6479',label='Resolved capture, 2 Å');axes[1].plot(t,np.array(boundaries[-1]['rates_cm3_molecule_s'])*1e9,'^:',color='#686868',label='Resolved capture, 2.5 Å');axes[1].set(xlabel=r'$T$ / K',ylabel=r'$k$ / $10^{-9}$ cm$^3$ molecule$^{-1}$ s$^{-1}$');axes[1].text(.04,.93,'(b)',transform=axes[1].transAxes);axes[1].legend(fontsize=7,loc='upper right',frameon=False)
    fig.savefig(folder/'mcpdft_capture_flux.pdf');fig.savefig(folder/'mcpdft_capture_flux.png',dpi=180)
    print(json.dumps(summary,indent=2,default=default))


if __name__=='__main__':main()
