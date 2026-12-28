"""SATI source-weighted diagnostics inspired by Huang, JCTC (2026).

These controls use the actual coupled thermal optical source and Hamiltonian.
They do not change populations, linewidths, couplings or basis tolerances.
"""
import numpy as np
from matrix_numerics.spectral_preanalysis import packet_moments,gram_diagnostics,run_matrix_preanalysis


def packet_preanalysis(source_norm2,image_norm2,cross,*,action_error,energy_offset=0.):
    """Reuse a packet and its available H image, with an explicit error ledger."""
    moments=packet_moments(source_norm2,image_norm2,cross,action_error=action_error,energy_offset=energy_offset)
    a,b=float(source_norm2),float(image_norm2);cross=complex(cross)
    if a>0 and b>0:
        cosine=cross/np.sqrt(a*b)
        # The Gram refers to normalized trial vectors, not nuclear Schmidt
        # ranks. Its resolution follows the already declared action budget.
        gram=np.array([[1.,cosine],[cosine.conjugate(),1.]],complex)
        uncertainty=2*action_error/np.sqrt(b)+(action_error/np.sqrt(b))**2
        overlap=gram_diagnostics(gram,entry_error_bound=uncertainty)
    else:overlap=None
    return dict(reference_doi='10.1021/acs.jctc.6c02112',moments=moments,
        normalized_trial_overlap=overlap,physical_operators_modified=False,
        optical_states_discarded=False,spectrum_qualified=False)


def run_spectral_preanalysis(request):
    if request.get('schema')!='matrix.sati.spectral_preanalysis_request.v1':
        raise ValueError('identified SATI spectral preanalysis request required')
    if 'packet_contractions' in request:
        identity=request.get('operator_sha256','')
        if len(identity)!=64 or any(c not in '0123456789abcdef' for c in identity):raise ValueError('identified original operator required')
        values=dict(request['packet_contractions'])
        cross=complex(*values.pop('cross_real_imag'))
        result=packet_preanalysis(cross=cross,**values)
        result['operator_sha256']=identity
    else:result=run_matrix_preanalysis(request,allow_state_count=False)
    return dict(result,schema='matrix.sati.spectral_preanalysis_result.v1')
