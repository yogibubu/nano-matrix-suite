import numpy as np
import pytest
from tests.test_master_equation_workflow import request
from matrix_kinetics.master_equation.workflow import run_request
from matrix_kinetics.master_equation.angular_blocks import run_independent_angular_capture


def test_independent_J_blocks_reproduce_complete_matrix_free_solution():
    source=request();well=source['wells'][0]
    for key in ('energy_cm','width_cm','log_counts'):well[key]=well[key]*2
    well['J']=[0,0,0,1,1,1]
    source['capture']['crp']=(np.array(source['capture']['crp']*2)*[1,1,1,2,2,2]).tolist()
    for channel in source['product_channels']:channel['crp']=channel['crp']*2
    full=run_request(source);split=run_independent_angular_capture(source)
    for original,result in zip(full['rows'],split['rows']):
        assert result['capture_rate_cm3_molecule_s']==pytest.approx(original['capture_rate_cm3_molecule_s'],rel=1e-12)
        for name,value in original['rates_cm3_molecule_s'].items():
            assert result['rates_cm3_molecule_s'][name]==pytest.approx(value,rel=1e-8)
    source['well_bath_parameters']['RC']['N2']['angular_frequency_fraction']=.1
    with pytest.raises(ValueError,match='couples'):run_independent_angular_capture(source)


@pytest.mark.parametrize('noise,accepted',[(1e-13,True),(1e-3,False)])
def test_positive_projection_keeps_original_full_residual_criterion(monkeypatch,noise,accepted):
    from matrix_kinetics.master_equation.states import StateMeasure
    from matrix_kinetics.master_equation.network import MasterEquationBuilder
    from matrix_kinetics.master_equation.solvers import BathCoupledEquation
    import matrix_kinetics.master_equation.solvers as owner
    state=StateMeasure('RC',[0.,1.],[1.,1.],[0.,0.],'same origin',('SAM',))
    equation=BathCoupledEquation(MasterEquationBuilder([state],300.).add_sink('RC','product',[1.,1.]).build(),[])
    monkeypatch.setattr(owner,'gmres',lambda *a,**k:(np.array([1.,-noise]),0))
    if not accepted:
        with pytest.raises(FloatingPointError):equation.stationary(np.array([1.,noise]))
    else:
        result=equation.stationary(np.array([1.,noise]))
        assert np.all(result.population>=0)
        assert result.relative_residual<1e-10
