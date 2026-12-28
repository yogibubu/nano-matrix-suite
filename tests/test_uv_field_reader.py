from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from prepare_uv_statistical_field import setup
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from tests.test_trinity_reduced_transition_polynomials import _case


def test_uv_reader_preserves_acquired_potential_and_both_metric_derivatives(tmp_path):
    _,_,field,result=_case(2,True)
    modal=_modalize_sonic_field(field);w,_,f3,f4,g1,g2=modal
    np.savez(tmp_path/'field.npz',frequencies_cm=w,cubic_cm=f3,semidiagonal_quartic_cm=f4,
        metric_first_cm=g1,metric_second_cm=g2)
    np.savez(tmp_path/'reference.npz',states=np.asarray(result.states),block_count=0)
    np.savez(tmp_path/'dipole.npz',D1=np.ones((3,2)),D2=np.ones((3,2,2)),D3_repeated_model=np.ones((3,2,2,2)))
    loaded,_,_=setup(tmp_path);actual=_modalize_sonic_field(loaded)
    for a,b in zip(actual[2:],modal[2:]):np.testing.assert_allclose(a,b,atol=2e-12,rtol=2e-12)
    assert np.any(actual[5])
