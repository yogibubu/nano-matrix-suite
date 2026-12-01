from decimal import Decimal,localcontext
import pytest
from matrix_kinetics.master_equation.precision import PrecisionRateGraph


@pytest.mark.parametrize('bits',[53,113,237])
@pytest.mark.parametrize('exponent',[3,25,60])
def test_precision_preserves_slow_loss_beside_extremely_fast_exchange(bits,exponent):
    fast='1e'+str(exponent)
    graph=PrecisionRateGraph(2,((0,1,fast),(1,0,fast)),dict(P=('1','2')))
    result=graph.stationary(['1','0'],precision_bits=bits)
    with localcontext() as context:
        context.prec=200
        frequency=Decimal(fast)
        expected=((frequency+2)/(3*frequency+2),frequency/(3*frequency+2))
        for actual,reference in zip(result.populations,expected):
            assert abs(Decimal(actual)-reference)<Decimal(2)**(-bits+5)
        assert abs(Decimal(result.sink_fluxes['P'])-1)<Decimal(2)**(-bits+5)
        if exponent>=25:
            # The residence imbalance is tiny but physically nonzero; binary64
            # generator promotion would already have lost one-unit exits.
            assert Decimal(result.populations[0])>Decimal(result.populations[1])


def test_precision_reachable_source_and_closed_component_checks():
    graph=PrecisionRateGraph(3,((0,1,'3'),),dict(P=('1','2','0')))
    result=graph.stationary(['1','0','0'])
    assert result.active_states==(0,1) and result.populations[2]=='0'
    with pytest.raises(ValueError,match='closed terminal'):
        PrecisionRateGraph(2,((0,1,'1'),),dict(P=('1','0'))).stationary(['1','0'])
    with pytest.raises(ValueError,match='state budget'):
        graph.stationary(['1','0','0'],maximum_states=2)
    with pytest.raises(ValueError,match='nonnegative'):
        PrecisionRateGraph(1,(),dict(P=('-1',))).stationary(['1'])
