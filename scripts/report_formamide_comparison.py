"""Assemble saved Oracle results; no electronic acquisition or nuclear solver."""
from pathlib import Path
import json, hashlib
import numpy as np
from full_metric_benchmark_common import require_compute_host
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field

require_compute_host()
root=Path('docs/science/formamide_reduced_20261122/oracle')
b=root/'harmonic_baseline'
gv=json.loads((root/'gvpt2_complete_metric.json').read_text())
sol=json.loads((b/'coupled_baseline.json').read_text())
lam=json.loads((b/'LAM_contraction.json').read_text())
cost=json.loads((root/'acquisition_cost_audit.json').read_text())
assert sol['selected_converged'], 'Selected frequencies AND intensities must pass two increments'
assert len(lam['cases'])==3 and all(x['finite_interval_converged'] for x in lam['cases'])
cm=219474.6313705
z=np.load(root/'common_curvilinear_field.npz')
field=SonicVPT2Input(*[z[f'f{k}'] for k in (2,3,4)],*[z[f'g{k}'] for k in range(3)],0.)
w,mapping,*_=_modalize_sonic_field(field)
mapping=mapping/(np.sqrt(w*cm)/HESSIAN_EIGENVALUE_TO_CM)[None,:]
mu=z['mu1']@mapping
harm_i=16.194107547*w*np.sum(abs(mu)**2,axis=0)/2
rows=[]
for i in range(12):
 target=tuple(int(i==j) for j in range(12));cases=[]
 for case in gv['cases']:
  ix=list(map(tuple,case['states'])).index(target)
  cases.append(dict(field=case['field'],origin_cm=case['transition_energies_cm'][ix],intensity_km_mol=case['intensities_km_mol'][ix]))
 rows.append(dict(mode_index=i+1,harmonic_cm=float(w[i]),harmonic_intensity_km_mol=float(harm_i[i]),
   gvpt2=cases,reference_block_origin_cm=sol['history'][0]['origins_cm'][i+1],
   reference_block_intensity_km_mol=sol['history'][0]['intensities_km_mol'][i+1],
   coupled_origin_cm=sol['history'][-1]['origins_cm'][i+1],coupled_intensity_km_mol=sol['history'][-1]['intensities_km_mol'][i+1]))
common=cost['shared_harmonic_hessian'];red=cost['harmonic_anharmonic_baseline_acquisition'];response=cost['shared_response_acquisition']
fit_seconds=json.loads((b/'field_fit_timing.json').read_text())['seconds']
dvr_seconds=json.loads((b/'LAM_production_timing.json').read_text())['seconds']
costs=dict(fit_seconds=fit_seconds,diagonal_DVR_seconds=dvr_seconds,reference_hessian=common,reduced_acquisition=red,standard_gvpt2=cost['standard_gvpt2'],shared_response=response,
    Hamiltonian_acquisition_cpu_seconds=dict(reduced=red['cpu_seconds']+common['cpu_seconds'],
       gvpt2=cost['standard_gvpt2']['full_quartic']['cpu_seconds']+common['cpu_seconds']),
    current_shared_response_pipeline_electronic_cpu_seconds=dict(reduced=response['cpu_seconds']+common['cpu_seconds']+red['cpu_seconds'],
       gvpt2=response['cpu_seconds']+common['cpu_seconds']),
    nuclear_wall_seconds=dict(reduced_selected=sol['nuclear_seconds'],reduced_including_fitting_and_DVR=sol['nuclear_seconds']+fit_seconds+dvr_seconds,gvpt2=gv['cases'][0]['total_nuclear_seconds']),
    serialized_elapsed_seconds_including_response=dict(reduced=response['summed_elapsed_seconds']+common['summed_elapsed_seconds']+red['summed_elapsed_seconds']+sol['nuclear_seconds']+fit_seconds+dvr_seconds,gvpt2=response['summed_elapsed_seconds']+common['summed_elapsed_seconds']+gv['cases'][0]['total_nuclear_seconds']),
    timing_scope='One measured nuclear execution. Electronic CPU times are sums of recorded jobs, not parallel campaign wall times. The common response already includes the Hessian jobs needed by the GVPT2 Hamiltonian, so those jobs are counted only once in the full spectral pipeline.')
for key in ('reference_hessian','reduced_acquisition','shared_response'):
 costs[key]={k:v for k,v in costs[key].items()if k!='rows'}
costs['standard_gvpt2']={name:{k:v for k,v in c.items()if k!='rows'}for name,c in costs['standard_gvpt2'].items()}
result=dict(schema='matrix.formamide.harmonic_anharmonic_comparison.v1',host=require_compute_host(),
    rows=rows,costs=costs,selected_history=sol['history'],contractions=lam['cases'],
    diagnostic_external_sums=sol['diagnostics']['external_state_sums'],
    input_sha256=sol['provenance']['input_sha256'],
    model_scope='Five individual bond stretches, three odd-coordinate diagonal DVRs, four normal complementary modes; all quadratic potential and kinetic couplings; diagonal SAM anharmonicities and diagonal metric derivatives are perturbative. Further mixed anharmonic terms are outside this starting-level comparison.',
    response_scope='Identical archived dipole Taylor model for both treatments. The distinct-index third derivatives use the archived minimum-norm completion: ranks 90/111 and 22/109. Frequencies and intensities test the saved common model, not absolute molecular intensity convergence.',
    molecular_accepted=False,
    source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in (root/'gvpt2_complete_metric.json',b/'coupled_baseline.json',b/'LAM_contraction.json',root/'acquisition_cost_audit.json')})
mixed_path=root/'mixed_refinement/mixed_refinement.json'
control_path=root/'mixed_refinement/basis_checks.json'
if mixed_path.exists() and control_path.exists():
 mixed=json.loads(mixed_path.read_text());control=json.loads(control_path.read_text())
 assert control['accepted'], 'The mixed field requires an independent excitation-domain control'
 assert mixed['diagnostics']['external_state_sums']==0
 assert mixed['provenance']['mixed_increment']['original_diagonal_stretching_terms_promoted'] is False
 for k,row in enumerate(rows,1):
  row['mixed_origin_cm']=mixed['history'][-1]['origins_cm'][k]
  row['mixed_intensity_km_mol']=mixed['history'][-1]['intensities_km_mol'][k]
 source_seconds=sol['diagnostics']['reference_preparation_seconds']
 costs['mixed_mechanical_acquisition_cpu_seconds']=costs['Hamiltonian_acquisition_cpu_seconds']['reduced']+cost['standard_gvpt2']['full_quartic']['cpu_seconds']
 costs['mixed_spectral_acquisition_cpu_seconds']=costs['current_shared_response_pipeline_electronic_cpu_seconds']['reduced']
 costs['mixed_nuclear_wall_seconds']=mixed['nuclear_seconds']+source_seconds+fit_seconds+dvr_seconds
 costs['mixed_nuclear_timing_scope']='Measured preparation and cumulative selection/convergence campaign, including the saved baseline-reference preparation once, fitting and production diagonal DVRs; excludes the separately identified normal-SAM diagnostic controls.'
 result['mixed_refinement']=dict(history=mixed['history'],provenance=mixed['provenance'],diagnostics=mixed['diagnostics'],basis_checks=control,
  source_reference_preparation_seconds=source_seconds,nuclear_selection_seconds=mixed['nuclear_seconds'],
  field_scope='The same five primitive bond stretches, three unchanged odd DVR coordinates and four complementary normal coordinates as the starting model. Mixed cubic/quartic terms with two coordinate indices and geminal bond-bond-bend cubics, including the corresponding mixed metric terms. Mixed derivatives are extracted from the archived full-field axis Hessians, whose acquisition cost is charged in full.',
  response_scope=result['response_scope'])
 result['schema']='matrix.formamide.harmonic_and_mixed_comparison.v2'
 result['source_sha256'][str(mixed_path)]=hashlib.sha256(mixed_path.read_bytes()).hexdigest()
 result['source_sha256'][str(control_path)]=hashlib.sha256(control_path.read_bytes()).hexdigest()
(root/'formamide_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(rows=rows,costs=costs),indent=2))
