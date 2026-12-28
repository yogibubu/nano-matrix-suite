"""Approved training-gate selection from the completed native Gram grid.

No grid search or electronic point is repeated. The selected candidate's
one native linear coefficient solve is replayed, then the unchanged full
validator tests all original controls. Selection is saved before that test.
"""
import argparse,json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(case,source,native,baseline,output,reference_regression,*,include_acquired_knots=False,expected_control_count=32):
    host=host_identity()
    from scipy.linalg import cho_factor,cho_solve
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics.capture_pair_fit import select_training_admissible_candidate
    from matrix_kinetics.capture_pair_fit import __file__ as selector_path
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
    from compare_radial_gram_capture import run as validate
    out=native/'radial_angular'
    request=json.loads((out/'request.json').read_text())
    native_inputs=json.loads((native/'comparison_request.json').read_text())
    audit_request=json.loads((out/'training_audit/request.json').read_text())
    audit=json.loads((out/'training_audit/summary.json').read_text())
    if (sha256_file(out/'request.json')!=audit_request['native_request_sha256']
            or sha256_file(out/'training.npz')!=audit_request['training_arrays_sha256']
            or sha256_file(source/'fit_root_followed/endpoints.npz')!=request['observations_sha256']
            or sha256_file(baseline)!=native_inputs['baseline_sha256']
            or sha256_file(case)!=native_inputs['case_sha256']
            or request['control_ids']!=native_inputs['control_ids']):
        raise ValueError('native grid, training data or observation roles changed')
    expected_candidates=int(np.prod([len(request[k]) for k in ('radial_width_fractions','angular_widths','partner_width_ratios','mixtures','noises')]))
    if request['physical_variants']!=['fixed_radial_baseline'] or audit['candidate_count']!=expected_candidates:
        raise ValueError('the approved fixed-baseline native grid is required')
    rows=sorted(audit['candidates'],key=lambda r:(r['radial_width_fraction'],r['angular_width'],
        r['partner_width_ratio'],r['mixture'],r['noise']))
    selected=select_training_admissible_candidate(rows)
    output.mkdir(parents=True,exist_ok=True)
    selection=dict(schema='matrix.capture.training-admissible-gram-selection.v1',host=host,
        authorization='User approved original maximum training E/G gates before native deletion score, 2026-12-11',
        energy_gate_hartree=1e-4,gradient_gate_au=1e-4,
        native_request_sha256=sha256_file(out/'request.json'),
        training_arrays_sha256=sha256_file(out/'training.npz'),
        audit_sha256=sha256_file(out/'training_audit/summary.json'),
        selector_sha256=sha256_file(selector_path),driver_sha256=sha256_file(__file__),
        selected=selected,candidate_count=len(rows),training_qualified_count=audit['training_qualified_count'],
        independent_controls_used_for_selection=False,new_qm_points=0)
    manifest=output/'selection.json'
    if manifest.exists() and json.loads(manifest.read_text())!=selection:raise ValueError('saved scientific selection changed')
    atomic_json_write(manifest,selection,allow_nan=False)
    # Replay only the chosen candidate, using the native algebra verbatim.
    data=np.load(out/'training.npz');q,dq,targets=data['q'],data['dq'],data['targets']
    na,nb=request['fragment_sizes'];dimension=q.shape[1]
    lengths=np.r_[selected['radial_width_fraction']*request['radial_training_span'],
        np.full(na,selected['angular_width']),np.full(nb,selected['angular_width']*selected['partner_width_ratio']),
        np.full(na*nb,selected['angular_width'])]
    residual=EnvelopedHermiteResidual(q,dq,np.zeros(targets.shape[0]),lengths,selected['mixture'],
        request['envelope_normalization'],reflection=(1.,)*dimension,envelope_indices=(0,),
        envelope_feature_power=-4,symmetry_permutations=tuple(tuple(p) for p in request['feature_permutations']))
    covariance=residual.covariance(q,dq)
    scale=np.sqrt(np.maximum(np.diag(covariance),1e-30));correlation=covariance/scale[:,None]/scale[None,:]
    factor=cho_factor(correlation+selected['noise']**2*np.eye(len(covariance)),lower=True)
    coefficients=cho_solve(factor,targets/scale[:,None])[:,0]/scale
    error=(covariance@coefficients-targets[:,0]).reshape(len(q),-1)
    if abs(error).max()>1e-4:raise ValueError('chosen candidate failed the unchanged training gates on replay')
    residual.coefficients=coefficients
    template=PairResidualInteraction.from_dict(json.loads((out/'candidate_field.json').read_text()))
    field=PairResidualInteraction(template.pair,template.chart,residual)
    parent=output/'selected_parent_field.json';atomic_json_write(parent,field.to_dict(),allow_nan=False)
    atomic_json_write(output/'training_replay.json',dict(
        training_energy_max=float(abs(error[:,0]).max()),training_gradient_max=float(abs(error[:,1:]).max()),
        training_pass=True,selected_field_sha256=sha256_file(parent),potential_id=field.potential_id,
        coefficient_search_repeated=False,native_coefficient_solves=1,control_targets_used=False),allow_nan=False)
    print(json.dumps(dict(selected=selected,training_pass=True)),flush=True)
    validate(case,source,baseline,output,reference_regression,selected_field=parent,include_acquired_knots=include_acquired_knots,expected_control_count=expected_control_count)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('case','source','native','baseline','output','reference_regression'):p.add_argument(n,type=Path)
    a=p.parse_args();run(*(getattr(a,n).resolve() for n in ('case','source','native','baseline','output','reference_regression')))
