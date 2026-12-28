"""Frozen-domain and protected-kernel coherence with the native GDV port.

Geometry-free policy algebra; execute numerical tests on an authorized host.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from matrix_smith.models import GICDefinition, GICPrimitive, FrozenGIC
from matrix_smith import transition_state_conditioning as ts
from matrix_smith import minimum_domain_conditioning as audits
from matrix_smith.primitive_handoff import bind_oracle_domains
from matrix_smith.definition_serialization import _primitive_line, _parse_primitive_line
from matrix_smith.gic_serialization import gic_definition_to_dict, gic_definition_from_dict
from matrix_oracle.sonic_contract_builder import _primary_coordinate_domain
from matrix_chem.primitive_coordinates import Primitive
from matrix_chem.coordinate_atlas_contract import (
    COORDINATE_REACTION_DISTANCE_ONLY, COORDINATE_TS_SUPPORT,
)


def fixture(monkeypatch, *, family='BEND'):
    primitives = tuple(GICPrimitive(f'P{i}', f'P{i}', family, 'A', (1, 2, 3),
                                   domain_id=f'CENTER:{1+i//2}') for i in range(4))
    gics = tuple(FrozenGIC(f'Q{i}', f'Q{i}', family, 'A1', p.identifier, '',
                          ((p.identifier, 1.),)) for i, p in enumerate(primitives))
    definition = GICDefinition('TEST', 'C1', True, 4, 4, 4, ((0., 0., 0.),), primitives, gics)
    rows = np.array([[1.,0.,0.,0.,0.,0.], [.9,.2,0.,0.,0.,0.],
                     [.8,0.,.4,0.,0.,0.], [.7,0.,0.,.5,0.,0.]])
    index = {p.identifier:i for i,p in enumerate(primitives)}

    def coefficients(d):
        c = np.zeros((len(d.gics), len(primitives)))
        for i,g in enumerate(d.gics):
            for name,value in g.coefficients:
                c[i,index[name]] += value
        return c

    monkeypatch.setattr(ts, 'build_gic_b_matrix', lambda d: SimpleNamespace(rows=coefficients(d) @ rows))
    monkeypatch.setattr(ts, '_normalized_gic_chart_condition',
                        lambda d: audits._normalized_condition(coefficients(d) @ rows, rank_tolerance=1e-7)[0])
    return definition, coefficients


def test_domain_local_block_never_crosses_centers(monkeypatch):
    definition, coefficients = fixture(monkeypatch)
    local = ts._b_orthogonal_salc_block_candidate(definition, block_families=('BEND',), require_same_domain=True)
    relaxed = ts._b_orthogonal_salc_block_candidate(definition, block_families=('BEND',), require_same_domain=False)
    assert local is not None and relaxed is not None
    c = coefficients(local)
    np.testing.assert_array_equal(c[:2,2:], 0.)
    np.testing.assert_array_equal(c[2:,:2], 0.)
    assert np.count_nonzero(coefficients(relaxed)[2:,:2]) > 0


def test_unknown_or_composite_domain_does_not_get_inferred(monkeypatch):
    definition, _ = fixture(monkeypatch)
    primitive = replace(definition.primitives[3], domain_id='')
    definition = replace(definition, primitives=(*definition.primitives[:3], primitive))
    gic = replace(definition.gics[0], coefficients=(('P0', 1.), ('P2', .2)))
    definition = replace(definition, gics=(gic, *definition.gics[1:]))
    assert ts._b_orthogonal_salc_block_candidate(definition, block_families=('BEND',), require_same_domain=True) is None


@pytest.mark.parametrize('semantic', ['DISTANCE_ONLY', 'TS_SUPPORT_DISTANCE'])
def test_protected_radial_source_stays_direct(monkeypatch, semantic):
    definition, coefficients = fixture(monkeypatch, family='STRETCH')
    definition = replace(definition, primitives=(*definition.primitives[:3],
                         replace(definition.primitives[3], semantic_type=semantic)))
    trial = ts._b_orthogonal_salc_block_candidate(definition, block_families=('STRETCH',))
    assert trial is not None
    np.testing.assert_array_equal(coefficients(trial)[3], [0.,0.,0.,1.])
    np.testing.assert_array_equal(coefficients(trial)[:3,3], 0.)


def test_frozen_domain_binding_changes_only_metadata():
    primitive = GICPrimitive('P1', 'R1', 'STRETCH', 'R', (1,2), semantic_type='DISTANCE_ONLY')
    source = replace(primitive, domain_id='PRIMARY_TOPOLOGY::BOND:1-2', semantic_type='OTHER')
    definition = GICDefinition('TEST', 'C1', False, 1, 1, 1, ((0.,0.,0.),(1.,0.,0.)),
                               (primitive,), (FrozenGIC('Q1','Q1','STRETCH','A','P1','R(1,2)'),))
    bound = bind_oracle_domains(definition, SimpleNamespace(candidates=(source,)))
    assert bound.gics == definition.gics
    assert bound.reference_coordinates_angstrom == definition.reference_coordinates_angstrom
    assert bound.primitives[0] == replace(primitive, domain_id=source.domain_id)
    assert bind_oracle_domains(bound, SimpleNamespace(candidates=(source,))) == bound
    assert _parse_primitive_line(_primitive_line(bound.primitives[0])) == bound.primitives[0]
    assert gic_definition_from_dict(gic_definition_to_dict(bound)) == bound
    legacy = gic_definition_to_dict(bound)
    legacy['definition']['primitives'][0].pop('domain_id')
    assert gic_definition_from_dict(legacy).primitives[0].domain_id == ''


def test_existing_and_inserted_kernel_distances_keep_distinct_roles():
    existing = GICPrimitive('P1','R1','STRETCH','R',(1,2))
    candidates = ts._with_prescribed_distance_only_primitives((existing,), ((1,2),(2,3),(1,3)))
    contract = SimpleNamespace(interactions=(
        SimpleNamespace(coordinate_role=COORDINATE_REACTION_DISTANCE_ONLY, endpoint_a=('ATOM','1'),endpoint_b=('ATOM','2')),
        SimpleNamespace(coordinate_role=COORDINATE_TS_SUPPORT,endpoint_a=('ATOM','2'),endpoint_b=('ATOM','3'))))
    candidates = ts._with_transition_state_reaction_distance_family(candidates, ((1,2),(2,3),(1,3)), coordinate_atlas_contract=contract)
    by_pair = {p.atoms:p for p in candidates}
    assert by_pair[(1,2)].semantic_type == 'DISTANCE_ONLY'
    assert by_pair[(2,3)].semantic_type == 'TS_SUPPORT_DISTANCE'
    assert by_pair[(1,3)].semantic_type == 'REACTION_DISTANCE'


def test_ring_plane_domains_are_local_to_the_frozen_face():
    rings = ((0,1,2,3),(1,4,5,2))
    height = Primitive('out_of_plane_height',(0,1,2,3))
    flap = Primitive('signed_face_flap',(0,),ref=(1,2,3))
    hinge = Primitive('face_hinge',rings[0],ref=rings[1],frame_atoms=(1,2))
    assert _primary_coordinate_domain(height,rings) == 'PRIMARY_TOPOLOGY::RING:1::HEIGHT'
    assert _primary_coordinate_domain(flap,rings) == 'PRIMARY_TOPOLOGY::FACE:1::FLAP'
    assert _primary_coordinate_domain(hinge,rings) == 'PRIMARY_TOPOLOGY::HINGE:1|2::EDGE:2-3'
    reversed_hinge = replace(hinge,atoms=hinge.ref,ref=hinge.atoms,frame_atoms=(2,1))
    assert _primary_coordinate_domain(reversed_hinge,rings) == _primary_coordinate_domain(hinge,rings)
