"""The retained Cs plane and transported SMITH field must describe the path."""
from pathlib import Path
import sys
import numpy as np
import pytest
from matrix_smith.models import GICPointGroupOperation
from matrix_smith.definition_io import _apply_symmetry_group_limit
from matrix_smith import evaluate_gic_values,write_sonic_build_sections_from_cartesian

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from smith_cs_path import build_cs_saddle_definition,SmithCsChart,cs_transverse_modes
from formaldehyde_elimination import MASSES
from qualify_public_pes import hessian

X=np.array([[0.,0.,0.],[1.17442,0.,0.],[-.58795,1.52357,0.],[-1.03290,.32335,0.]])


def operation(label,matrix,permutation):
    return GICPointGroupOperation(label,tuple(map(tuple,matrix)),permutation)


@pytest.mark.parametrize('reverse',[False,True])
def test_cs_cap_preserves_molecular_plane_instead_of_endpoint_h_exchange(reverse):
    identity=operation('E',np.eye(3),(1,2,3,4))
    exchange=operation('sigma_xz',np.diag([1,-1,1]),(1,2,4,3))
    plane=operation('sigma_xy',np.diag([1,1,-1]),(1,2,3,4))
    mirrors=[exchange,plane] if not reverse else [plane,exchange]
    group,selected=_apply_symmetry_group_limit('C2v',(identity,*mirrors),'Cs')
    assert group=='Cs' and selected==(identity,plane)


def test_cs_cap_retains_legacy_choice_when_no_pointwise_plane_exists():
    identity=operation('E',np.eye(3),(1,2,3,4))
    mirror=operation('sigma_xz',np.diag([1,-1,1]),(1,2,4,3))
    assert _apply_symmetry_group_limit('C2v',(identity,mirror),'Cs')[1]==(identity,mirror)


@pytest.fixture(scope='module')
def definition(tmp_path_factory):
    return build_cs_saddle_definition(X,['C','O','H','H'],tmp_path_factory.mktemp('cs_path'))


def test_generated_saddle_contract_has_five_even_one_odd_coordinate(definition):
    assert definition.point_group=='Cs'
    assert [g.irrep for g in definition.gics].count("A'")==5
    assert [g.irrep for g in definition.gics].count("A''")==1
    reference=np.array(definition.reference_coordinates_angstrom)
    # ORACLE may orient the molecule; atom identities and geometry must persist.
    np.testing.assert_allclose(np.linalg.norm(reference[:,None]-reference[None,:],axis=-1),
                               np.linalg.norm(X[:,None]-X[None,:],axis=-1),atol=2e-11)


def test_cs_limit_at_c2v_minimum_has_same_parities(tmp_path):
    x=np.array([[0.,0.,0.],[1.21,0.,0.],[-.584,.934,0.],[-.584,-.934,0.]])
    source=tmp_path/'minimum.xyz';source.write_text('4\nminimum\n'+'\n'.join(a+' '+' '.join(map(str,v)) for a,v in zip(['C','O','H','H'],x))+'\n')
    d=write_sonic_build_sections_from_cartesian(source,tmp_path/'minimum.xyzin',symmetrize=True,symmetry_group='Cs')
    assert [g.irrep for g in d.gics].count("A'")==5
    assert [g.irrep for g in d.gics].count("A''")==1


def test_smith_backtransform_and_molecular_plane_parity(definition):
    chart=SmithCsChart(definition,X,MASSES);delta=np.linspace(-.001,.001,6)
    y=chart.reconstruct(chart.q+delta)
    np.testing.assert_allclose(evaluate_gic_values(definition,coordinates_angstrom=y),chart.q+delta,atol=3e-12)
    mirrored=y.copy();mirrored[:,2]*=-1
    transformed=evaluate_gic_values(definition,coordinates_angstrom=mirrored)-chart.q
    parity=np.array([1 if g.irrep=="A'" else -1 for g in definition.gics])
    np.testing.assert_allclose(transformed,parity*delta,atol=3e-12)
    numerical=np.column_stack([(chart.reconstruct(chart.q+e)-chart.reconstruct(chart.q-e)).ravel()/(2e-5) for e in np.eye(6)*1e-5])
    np.testing.assert_allclose(chart.jacobian(),numerical,atol=2e-8)


def test_nonstationary_wilson_hessian_matches_direct_internal_surface(definition):
    chart=SmithCsChart(definition,X,MASSES)
    def potential(x):
        return sum((np.linalg.norm(x[i]-x[j])-(1+.1*(i+j)))**2 for i in range(4) for j in range(i))
    result=cs_transverse_modes(potential,X,MASSES,definition,step=3e-4,b_step=3e-4)
    direct=hessian(lambda q:potential(chart.reconstruct(q)),chart.q,3e-4)
    np.testing.assert_allclose(result['partial_hessian'],direct,atol=3e-5,rtol=3e-5)


def test_declarative_reaction_path_input_needs_only_prior_group_and_reference(tmp_path):
    from matrix_smith import write_smith_build_sections_from_input
    source=tmp_path/'saddle.smith.xyz';target=tmp_path/'saddle.xyzin'
    source.write_text('4\nCs channel\n'+'\n'.join(a+' '+' '.join(map(str,v)) for a,v in zip(['C','O','H','H'],X))+'\n#SMITH\ntask_regime = reaction_path\nsymmetry_group = Cs\n')
    definition=write_smith_build_sections_from_input(source,target)
    assert definition.point_group=='Cs'
    assert [g.irrep for g in definition.gics].count("A'")==5
    assert [g.irrep for g in definition.gics].count("A''")==1
    assert '#ORACLE_TRANSITION_STATE_GEOMETRY' in target.read_text()


def test_reaction_path_input_rejects_missing_a_priori_group(tmp_path):
    from matrix_smith import write_smith_build_sections_from_input
    source=tmp_path/'missing.smith.xyz'
    source.write_text('4\nCs channel\n'+'\n'.join(a+' '+' '.join(map(str,v)) for a,v in zip(['C','O','H','H'],X))+'\n#SMITH\ntask_regime = reaction_path\n')
    with pytest.raises(ValueError,match='a priori symmetry_group'):
        write_smith_build_sections_from_input(source,tmp_path/'output.xyzin')
