"""Geometric internal-coordinate selection is explicit and molecule independent."""
from dataclasses import replace
import numpy as np
import pytest
from matrix_smith.models import GICDefinition,GICPrimitive
from matrix_smith.internal_analysis import build_internal_analysis_definition
from matrix_smith.evaluation import build_gic_b_matrix


def example():
    x=((0.,0.,0.),(.96,0.,0.),(-.24,.93,0.))
    p=(GICPrimitive('r1','r1','STRETCH','R',(1,2)),
       GICPrimitive('r2','r2','STRETCH','R',(1,3)),
       GICPrimitive('a1','a1','BEND','A',(2,1,3)))
    return GICDefinition('test','C1',False,3,0,3,x,p,())


def test_geometric_internal_chart_spans_vibrations_without_changing_source():
    d=example();out=build_internal_analysis_definition(d,atom_symbols=('O','H','H'))
    assert out.rank==3 and len(out.gics)==3
    assert d.gics==() and d.rank==0
    assert all(p.function in {'R','A','D','L'} for p in out.primitives)
    B=np.asarray(build_gic_b_matrix(out).rows)
    assert np.linalg.matrix_rank(B)==3


def test_incomplete_pool_fails_without_cartesian_completion():
    d=example();d=replace(d,primitives=d.primitives[:2],candidate_count=2)
    with pytest.raises(ValueError,match='rank|independent|completion'):
        build_internal_analysis_definition(d,atom_symbols=('O','H','H'))


def test_default_C1_chart_keeps_individual_bond_coordinates():
    out=build_internal_analysis_definition(example(),atom_symbols=('O','H','H'))
    assert {g.coefficients for g in out.gics}=={
        (('r1',1.),),(('r2',1.),),(('a1',1.),)}
    assert not out.symmetrize


def test_symmetry_combinations_require_explicit_opt_in():
    out=build_internal_analysis_definition(example(),atom_symbols=('O','H','H'),
                                          symmetry_adaptation=True)
    assert any(len(g.coefficients)>1 for g in out.gics)


def test_rotation_preserves_internal_metric_spectrum():
    d=example();a=.37;R=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    q=replace(d,reference_coordinates_angstrom=tuple(map(tuple,np.asarray(d.reference_coordinates_angstrom)@R.T+[1.,2.,3.])))
    a=build_internal_analysis_definition(d,atom_symbols=('O','H','H'))
    b=build_internal_analysis_definition(q,atom_symbols=('O','H','H'))
    A=np.asarray(build_gic_b_matrix(a).rows);B=np.asarray(build_gic_b_matrix(b).rows)
    weights=np.repeat([15.9949,1.0078,1.0078],3)
    assert np.allclose(np.linalg.eigvalsh((A/weights)@A.T),np.linalg.eigvalsh((B/weights)@B.T),atol=1.e-10)
