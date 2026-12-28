"""Grid controls and shared same-level gate for completed scalar reconstruction."""
import json,socket
from dataclasses import replace
import numpy as np
import recalculate_ethane_local_torsion_rates as kinetic
import qualify_adiabatic_lam_sam_oracle as portability
from compute_reference_lam_rates import source_path
from freeze_reference_sctst_sct import compute_spectra,complete_statistics
from matrix_kinetics.molecular_qualification import run_molecular_qualification

ROOT=kinetic.ROOT;OUT=ROOT/'docs/reports/five_hessian_full_channel_20261027/H_C2H6'

def run():
    if socket.gethostname()!='oracle.sns.it':raise RuntimeError('verified Oracle required')
    report=json.loads((OUT/'complete_rate_comparison.json').read_text())
    portability.coupled.OUT=OUT
    kinetic.frozen_measure=portability.portable_frozen_measure
    d,domain,summary=kinetic.inputs()
    path,values,description=source_path('H_C2H6',d['states'],fields_directory=OUT/'path_fields')
    lam0=d['extra_spectral_sectors'][0]['ground_included_in_source_cm']
    d.update(path=replace(path,adiabatic_potential_cm=path.adiabatic_potential_cm+lam0),values=values+lam0)
    baseline=np.array(report['fitted_rates']);controls={}
    for label,parameters in [('spatial6',dict(subdivisions=6)),('energy5',dict(de=5.))]:
        target=OUT/(label+'.json')
        if target.exists():result=json.loads(target.read_text())
        else:
            e,table,diagnostics=compute_spectra(d,only_hybrid=True,**parameters)
            stats=complete_statistics(d,e,table,save_spectra=False)
            result=dict(temperatures_K=d['T'].tolist(),rates=stats['rates'][0].tolist(),relative_changes=(stats['rates'][0]/baseline-1).tolist(),compute_host=socket.gethostname())
            target.write_text(json.dumps(result,indent=2)+'\n')
        controls[label]=result['relative_changes'];print('NUMERICAL_CONTROL',label,max(map(abs,controls[label])),flush=True)
    request=json.loads((ROOT/'docs/reports/molecular_protocol_closure_20261027/ethane_SAM_selection_request.json').read_text())
    request.update(component='scalar_reconstruction',candidate_rates=report['fitted_rates'],reference_rates=report['original_PES_rates'],numerical_relative_changes=controls,
        evidence_source_files=[str((OUT/'complete_rate_comparison.json').relative_to(ROOT)),str((OUT/'coverage_plan.json').relative_to(ROOT))],
        scope='Complete same-model molecular rates with common fixed torsional DVR sectors; not the path-dependent LAM comparison')
    (OUT/'qualification_request.json').write_text(json.dumps(request,indent=2)+'\n')
    result=run_molecular_qualification(request);(OUT/'qualification_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('FIVE_HESSIAN_QUALIFICATION',result,flush=True)
if __name__=='__main__':run()
