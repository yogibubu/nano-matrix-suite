"""Energy-only junChS reference conventions; no electronic jobs."""
import pytest
from matrix_link.junchs_energy import junchs_molpro_energy_backend


@pytest.mark.parametrize('multiplicity,reference,cc,mp',[(1,'RHF','CCSD(T)','MP2'),(2,'ROHF','RCCSD(T)','RMP2')])
def test_junchs_energy_reference(multiplicity,reference,cc,mp):
    result=junchs_molpro_energy_backend(multiplicity=multiplicity)
    assert result.resolution['reference']==reference
    assert result.resolution['derivatives_qualified'] is False
    assert result.gradient_mode=='energy'
    assert result.resume_completed_composite_terms
    assert [t.coefficient for t in result.composite_terms]==[1.,64/37,-64/37,1.,-1.]
    assert [t.backend.method for t in result.composite_terms]==[cc,mp,mp,mp+';core',mp]
    assert all(t.backend.multiplicity==multiplicity and t.backend.gradient_mode=='energy' for t in result.composite_terms)
    assert all(t.backend.properties==('energy',) for t in result.composite_terms)


@pytest.mark.parametrize('multiplicity',[0,-1,1.5,True])
def test_junchs_energy_rejects_invalid_spin(multiplicity):
    with pytest.raises(ValueError):junchs_molpro_energy_backend(multiplicity=multiplicity)
