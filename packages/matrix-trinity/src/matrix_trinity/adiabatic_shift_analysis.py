"""Huang--Rhys diagnostics for the parallel-mode AS reference in SATI.

These are harmonic displacement measures, not occupations of a DVR state
or a factorization of a nonadiabatically coupled spectrum.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


def huang_rhys_factors(model):
    """Return S_k=Delta_k^2/2 in the initial dimensionless normal basis.

    q=(a+a^dagger)/sqrt(2). The map and shift refer to relaxed harmonic
    origins, so residual initial forces have already been accounted for by
    the standard harmonic-model constructor. A nonparallel AH model does
    not have an independent Poisson progression for each initial mode.
    """
    wi=model.initial_frequencies_cm;wf=model.final_frequencies_cm
    j=model.mode_map
    relative=np.linalg.norm(j.T@np.diag(wf*wf)@j-np.diag(wi*wi),2)/max(wi)**2
    metric=np.linalg.norm(j.T@j-np.eye(len(wi)),2)
    if relative>1e-10 or metric>1e-10:
        raise ValueError('Huang--Rhys Poisson factors require parallel AS curvatures and metrics')
    displacement=-np.sqrt(wi)*np.linalg.solve(j,model.final_shift_dimensionless/np.sqrt(wf))
    factors=.5*displacement**2
    return dict(frequencies_cm=wi.tolist(),dimensionless_displacement=displacement.tolist(),
        huang_rhys=factors.tolist(),total_huang_rhys=float(factors.sum()),
        reorganization_cm=float(factors@wi),zero_temperature_FC_origin_fraction=float(np.exp(-factors.sum())),
        curvature_relative_residual=float(relative),metric_residual=float(metric),
        coordinate_basis='initial dimensionless normal modes',
        scope='harmonic AS displacement diagnostic; no DVR probabilities or coupled-state assignments inferred')


def run_adiabatic_shift_analysis(request):
    from .state_displaced_oscillators import independent_quadratic_harmonic_models
    if request.get('schema')!='matrix.sati.adiabatic_shift_analysis_request.v1':
        raise ValueError('identified AS-analysis request required')
    path=Path(request['fields_json']);raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=request['fields_sha256']:
        raise ValueError('AS field fingerprint differs')
    fields=json.loads(raw);models=independent_quadratic_harmonic_models(fields['initial'],fields['final'],fields['optical'])
    labels=request['state_labels']
    if len(labels)!=len(models) or len(set(labels))!=len(labels) or not request['coordinate_basis_id']:
        raise ValueError('one identified label per AS state and a nuclear-basis identity required')
    return dict(schema='matrix.sati.adiabatic_shift_analysis_result.v1',
        fields_sha256=request['fields_sha256'],coordinate_basis_id=request['coordinate_basis_id'],
        states=[dict(state=label,**huang_rhys_factors(model)) for label,model in zip(labels,models)],
        new_electronic_jobs=0,spectrum_qualified=False)
