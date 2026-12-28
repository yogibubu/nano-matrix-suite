"""TRINITY/PDVCI planning diagnostics for a fixed finite Hamiltonian.

Huang, JCTC (2026), DOI 10.1021/acs.jctc.6c02112. State-population estimates
and full filtered-source overlaps guide allocation; selected-state energies,
properties, promotion rules and completeness checks remain with their owners.
"""
from matrix_numerics.spectral_preanalysis import run_matrix_preanalysis


def run_spectral_preanalysis(request):
    if request.get('schema')!='matrix.trinity.spectral_preanalysis_request.v1':
        raise ValueError('identified TRINITY spectral preanalysis request required')
    result=run_matrix_preanalysis(request,allow_state_count=True)
    return dict(result,schema='matrix.trinity.spectral_preanalysis_result.v1',
        root_selection_modified=False,promotion_thresholds_modified=False)
