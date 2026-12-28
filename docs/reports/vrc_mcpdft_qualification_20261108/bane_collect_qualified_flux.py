"""Summarize saved flux using an explicitly supplied qualified BANE context.

This historical report helper loads archived numerical results, never a private
setup-script prefix. It does not acquire electronic data or construct a field.
"""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from matrix_kinetics.vrc_resolved import ResolvedSurfaceFlux, thermal_resolved_statistics


def collect_qualified_flux(*, base, binding, temperatures, interaction):
    """Write the historical summary and retain every qualification gate."""
    base=Path(base)
    temps=temperatures
    f=interaction
    source=base/'resolved_qualified_14_refined'
    record=json.loads((source/'result.json').read_text())
    with np.load(source/'resolved.npz',allow_pickle=False) as d:
        r=ResolvedSurfaceFlux(d['energy_cm'],d['j'],d['crp'],d['standard_error'],
            record.get('reference','rigid-electronic-separated-fragment-zero'),
            record['provenance'],replicate_crp=d['replicate_crp'])
    final=thermal_resolved_statistics(r,*binding.fragments,temps)
    coarse=replace(r,energy_cm=r.energy_cm[::2],crp=r.crp[:,::2],replicate_crp=r.replicate_crp[:,:,::2],standard_error=r.standard_error[:,::2]);ec=thermal_resolved_statistics(coarse,*binding.fragments,temps)['mean'];mask=r.energy_cm<=10000;ecut=replace(r,energy_cm=r.energy_cm[mask],crp=r.crp[:,mask],replicate_crp=r.replicate_crp[:,:,mask],standard_error=r.standard_error[:,mask]);et=thermal_resolved_statistics(ecut,*binding.fragments,temps)['mean']
    prior=[json.loads((base/f'resolved_qualified_{p}_balanced/result.json').read_text())for p in(10,12)];p10,p12=[np.array(v['rates_cm3_molecule_s'])for v in prior];delta=np.maximum(abs(p10/p12-1),abs(p12/final['mean']-1));tail=json.loads((base/'capture_J_tail_bound.json').read_text());tail_bound=np.array(tail['tail']['mean'])+2*np.array(tail['tail']['standard_error']);error=2*final['standard_error']/final['mean'];grid=abs(ec/final['mean']-1);energytail=abs(et/final['mean']-1);budget=delta+error+tail_bound/final['mean']+grid+energytail
    canonical=json.loads((base/'canonical_refined/result.json').read_text());field_qa=json.loads((base/'qualified_implementation_bound/qualification.json').read_text());selected=np.array(record['provenance']['selected_surface_indices']);fractions={}
    for name,index in [('inner',0),('outer',len(record['candidate_distances_angstrom'])-1),('separated',len(record['candidate_distances_angstrom']))]:
     m=selected==index;part=replace(r,crp=r.crp*m,replicate_crp=r.replicate_crp*m[None]);fractions[name]=(thermal_resolved_statistics(part,*binding.fragments,temps)['mean']/final['mean']).tolist()
    checks=dict(field=field_qa['physical_field_qualified'],canonical=canonical['converged'],potential_identity=record['potential_id']==canonical['potential_id']==f.potential_id,combined_empirical_flux_error=bool(np.all(budget<.01)),no_J_tail_at_last_tested_shell=tail['largest_J_shell_value']==0,all_surfaces_retained=record['surface_support_pass'])
    report=dict(schema='matrix.bane.qualified_capture_flux.v1',qualified=bool(all(checks.values())),checks=checks,potential_id=f.potential_id,implementation_id=f.implementation_id,temperature_K=temps,capture_rate_cm3_molecule_s=final['mean'],standard_error=final['standard_error'],twice_SE_relative=error,level_and_surface_change_relative=delta,energy_grid_relative_change=grid,energy_cutoff_relative_change=energytail,omitted_J_relative_bound=tail_bound/final['mean'],combined_empirical_relative_indicator=budget,canonical_positive_flux_cm3_molecule_s=canonical['rates_cm3_molecule_s'],canonical_boundary_optima=canonical['boundary_optima'],boundary_weighted_capture_fractions=fractions,radii_angstrom=record['candidate_distances_angstrom'],energy_grid_cm=[0,12000,10],J_grid=[0,300],shell_order=3,sobol_power=14,replicates=4,ownership=['relative_translation','fragment_rotation'],electronic_factor=1,internal_vibrational_states_included=False,quantity='rigid-fragment variational entrance capture, not product formation',scope='declared finite attachment-surface family; no global radial minimum claim',new_electronic_jobs=0)
    (base/'qualified_flux_summary.json').write_text(json.dumps(report,indent=2,default=lambda v:v.tolist()if isinstance(v,np.ndarray)else v.item()));print(json.dumps(report,indent=2,default=lambda v:v.tolist()if isinstance(v,np.ndarray)else v.item()),flush=True)
    if not report['qualified']:raise SystemExit(2)
    return report


if __name__ == "__main__":
    raise SystemExit("Call collect_qualified_flux with an explicit qualified context")
