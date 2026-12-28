"""Constrain one harmonic overtone dipole functional with the 36-point data.

For a degree-four dipole and harmonic spectators, the sign-averaged finite
contrast divided by 2*sqrt(2) is the 0->2 target moment. This is NOT an exact
anharmonic moment: fifth/higher terms and finite sign-design aliases remain.
Compare calibrated C and R models on the SAME anharmonic nuclear states.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from matrix_trinity import ContractedQuadratureBlock
from rovib_kinetic_polynomial_control import CoefficientPolynomial
from rovib_projected_property_control import project_polynomial
from reduce_fluoroethylene_operators import OPERATORS,BASIS
from fluoroethylene_reference import write_frozen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--correction-shape',choices=['bath','self'],default='bath')
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve()
    saved=np.load(a.raw);meta=json.loads(a.raw.with_suffix('.json').read_text())
    source=meta['source_candidate_metadata']
    if source['chart']!='curvilinear':raise ValueError('common C basis required')
    label=meta.get('dipole_field_label',source['field_label'])
    report_path=root/'dipole_validation36_report.json';validation=json.loads(report_path.read_text())
    measured=np.array(validation['observed_contrast']['mean_D'])
    predicted=np.array(validation['models'][label]['predicted_contrast']['mean_D'])
    denominator=11. if a.correction_shape=='bath' else 6.
    correction=(measured-predicted)/denominator;correction[2]=0.
    blocks=[]
    for b,detail in enumerate(source['block_details']):
        key=hashlib.sha256(json.dumps(detail['identity'],sort_keys=True).encode()).hexdigest()
        with np.load(root/'correlated_block_cache'/'curvilinear'/f'block_{b}_{key[:12]}.npz') as data:
            blocks.append(ContractedQuadratureBlock(data['coordinates'],data['values'],data['derivatives']))
    order=np.array(source['mode_order']);target=int(np.flatnonzero(order==0)[0]);terms={}
    if a.correction_shape=='self':
        powers=np.zeros(12,int);powers[target]=4;terms[tuple(powers)]=np.array(1.)
    else:
        for spectator in range(12):
            if spectator==target:continue
            powers=np.zeros(12,int);powers[target]=2;powers[spectator]=2
            terms[tuple(powers)]=np.array(1.)
    polynomial=CoefficientPolynomial(terms)
    print('PROJECT EXACT OVERTONE TRACE CORRECTION',len(saved['product_configurations']),flush=True)
    matrix=project_polynomial(polynomial,blocks,saved['product_configurations'],saved['precontraction_coefficients'])
    calibration=dict(host=host,driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_raw_sha256=hashlib.sha256(a.raw.read_bytes()).hexdigest(),dipole_field_label=label,
        validation_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
        observed_contrast_D=measured.tolist(),model_contrast_D=predicted.tolist(),
        correction_coefficients_D=correction.tolist(),
        definition=('delta mu_a = c_a q_0^2 sum_{j!=0} q_j^2; c=(observed-model contrast)/11'
            if a.correction_shape=='bath' else 'delta mu_a = c_a q_0^4; c=(observed-model contrast)/6')+'; common curvilinear chart; c_c=0 by Cs',
        correction_shape=a.correction_shape,
        harmonic_functional='For a total-degree-four DMS, contrast/(2 sqrt(2)) equals the harmonic ground-to-2nu9 dipole moment. The 12 spectator sign rows integrate pair products exactly.',
        scope=__doc__,heldout_new_points=0,
        limitations='Calibration uses all 36 points. Fifth/higher degree aliases are not bounded by this fit. Model convergence on actual anharmonic states is still required. No exact physical overtone intensity is inferred from the contrast alone.')
    a.output.mkdir(parents=True,exist_ok=True);name=a.raw.stem.removesuffix('_raw')+'_tracecal_v2'
    if a.correction_shape=='self':name+='_self'
    receipt=root/(name+'_calibration.json');write_frozen(receipt,calibration)
    model_receipt=root/f'overtone_calibration_v2_{label}_{a.correction_shape}_model.json'
    model=dict(schema='matrix.overtone.functional_calibration.v2',dipole_field_label=label,
        validation_sha256=calibration['validation_sha256'],correction_shape=a.correction_shape,
        definition=calibration['definition'],correction_coefficients_D=correction.tolist(),
        scope=calibration['limitations'])
    write_frozen(model_receipt,model)
    field_bytes=(root/f"field_{source['field_label']}.npz").read_bytes()
    if meta.get('dipole_field_label'):field_bytes+=(root/f'field_{label}.npz').read_bytes()
    digest=hashlib.sha256(field_bytes+model_receipt.read_bytes()+(root/'reference.json').read_bytes()).hexdigest()
    output={key:saved[key] for key in OPERATORS+BASIS}
    output['dipole_debye']=saved['dipole_debye']+correction[:,None,None]*matrix
    output['field_sha256']=digest
    path=a.output/(name+'_raw.npz')
    if path.exists():raise ValueError('preserve existing calibrated checkpoint')
    np.savez_compressed(path,**output)
    provenance=dict(meta);provenance.update(host=host,field_sha256=digest,
        dipole_calibration_file=model_receipt.name,calibration_run_receipt=receipt.name,driver_sha256=calibration['driver_sha256'],
        calibration_scope=calibration['limitations'])
    path.with_suffix('.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print('OVERTONE FUNCTIONAL CALIBRATED',name,'coefficient D',correction.tolist(),flush=True)


if __name__=='__main__':main()
