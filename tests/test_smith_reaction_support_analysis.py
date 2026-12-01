"""An opt-in chemical-distance chart must be general and preserve rank."""
from dataclasses import replace
import numpy as np
import pytest
from matrix_smith.models import GICPrimitive, GICDefinition, FrozenGIC
from matrix_smith.reaction_path import bond_change_analysis_definition
from matrix_smith.evaluation import build_gic_b_matrix


def sample_definition(permutation=(1, 2, 3)):
    x = np.array([[-1., 0., 0.], [0., 0., 0.], [.95, .25, 0.]])
    primitives = []
    for i, pair in enumerate([(1, 2), (2, 3), (1, 3)]):
        atoms = tuple(permutation[j-1] for j in pair)
        primitives.append(GICPrimitive(f'P{i+1}', f'R{i+1}', 'TS_REACTION_DISTANCE',
            'R', atoms, refs=('ORACLE_TS_SUPPORT_INTERCOMPONENT_CLOSEST',) if i == 2 else ()))
    primitives.append(GICPrimitive('P4', 'angle', 'BEND', 'A', tuple(permutation)))
    positions = np.zeros_like(x)
    for i, j in enumerate(permutation):
        positions[j-1] = x[i]
    gics = tuple(FrozenGIC(f'G{i}', p.name, p.family, 'A', p.identifier,
                          p.gaussian_expression(), ((p.identifier, 1.),))
                 for i, p in enumerate(primitives[:3]))
    return GICDefinition('SMITH', 'C1', False, 3, 3, 4,
                         tuple(map(tuple, positions)), tuple(primitives), gics)


@pytest.mark.parametrize('permutation', [(1, 2, 3), (3, 1, 2), (2, 3, 1)])
def test_closed_support_chord_is_replaced_by_bend_independent_of_atom_numbers(permutation):
    original = sample_definition(permutation)
    analysed = bond_change_analysis_definition(original, atom_symbols=['H']*3)
    assert len(original.primitives) == 4
    assert analysed.rank == analysed.target_rank == 3
    assert 'P3' not in {p.identifier for p in analysed.primitives}
    assert 'P4' in {p.identifier for p in analysed.primitives}
    matrix = np.array(build_gic_b_matrix(analysed).rows)
    assert np.linalg.matrix_rank(matrix) == 3


def test_unmarked_distances_and_uncovered_support_are_unchanged():
    original = sample_definition()
    no_marker = replace(original, primitives=tuple(replace(p, refs=()) for p in original.primitives))
    assert bond_change_analysis_definition(no_marker, atom_symbols=['H']*3) is no_marker
    missing_edge = replace(original, primitives=tuple(p for p in original.primitives if p.identifier != 'P2'))
    assert bond_change_analysis_definition(missing_edge, atom_symbols=['H']*3) is missing_edge


@pytest.mark.parametrize('permutation', [(1,2,3,4),(4,2,1,3),(2,4,3,1)])
def test_missing_reactive_bend_is_completed_by_native_referenced_pair(permutation):
    from matrix_smith.eckart_chart import build_eckart_constrained_gic_chart
    positions=np.array([[-1.,0.,0.],[0.,0.,0.],[1.,.002,0.],[0.,1.,.4]])
    reordered=np.empty_like(positions)
    for i,j in enumerate(permutation):reordered[j-1]=positions[i]
    primitives=[]
    for index,(function,atoms,family) in enumerate([
        ('R',(1,2),'TS_REACTION_DISTANCE'),('R',(2,3),'TS_REACTION_DISTANCE'),
        ('R',(1,3),'TS_REACTION_DISTANCE'),('R',(2,4),'STRETCH'),
        ('A',(1,2,4),'BEND'),('D',(1,2,4,3),'TORSION')]):
        primitives.append(GICPrimitive(f'P{index}',f'p{index}',family,function,
            tuple(permutation[i-1] for i in atoms),
            refs=('ORACLE_TS_SUPPORT_INTERCOMPONENT_CLOSEST',) if index==2 else ()))
    gics=tuple(FrozenGIC(f'G{i}',p.name,p.family,'A',p.identifier,
        p.gaussian_expression(),((p.identifier,1.),)) for i,p in enumerate(primitives))
    original=replace(sample_definition(),reference_coordinates_angstrom=tuple(map(tuple,reordered)),
        target_rank=6,rank=6,primitives=tuple(primitives),gics=gics)
    analysed=bond_change_analysis_definition(original,atom_symbols=['H']*4)
    assert analysed.rank==6
    assert 'P2' not in {p.identifier for p in analysed.primitives}
    assert any(p.function=='L' and p.ref_atoms for p in analysed.primitives)
    chart=build_eckart_constrained_gic_chart(analysed,reordered,np.ones(4))
    recovered=chart.geometry_at_displacement_angstrom(np.full(6,1e-4))
    assert np.all(np.isfinite(recovered))
    assert len(original.primitives)==6
