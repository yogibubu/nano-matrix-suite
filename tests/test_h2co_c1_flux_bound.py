"""Independent analytic check of the finite-path omitted-flux certificate."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit


@pytest.mark.parametrize('beta',[.001,.003])
def test_known_partial_action_gives_an_upper_bound_on_missing_flux(monkeypatch,beta):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
    from qualify_h2co_c1_literature import lower_missing_bound
    from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
    # The full inverted parabola has a known action. Only [-1,1], with
    # endpoint energy 500, is supplied to the finite-path certificate.
    model=SimpleNamespace(left=-1.,right=1.,potential=lambda x:1000-500*np.asarray(x)**2,
        joins=[dict(core_x=-.5),dict(core_x=.5)])
    B=np.sqrt(1000*kinetic_scale_cm())
    exact=quad(lambda E:expit(-2*np.pi*(1000-E)/B)*np.exp(-beta*E),0,500,epsabs=1e-12)[0]
    coarse=lower_missing_bound(model,500.,0.,np.array([beta]),np.ones(1),spatial_step=.01,energy_step=5.)[0]
    fine=lower_missing_bound(model,500.,0.,np.array([beta]),np.ones(1),spatial_step=.005,energy_step=2.5)[0]
    assert exact<=fine<=coarse
