"""Regress frozen molecular-complement failures without electronic calculations."""
import json
from pathlib import Path

import numpy as np
import pytest
from matrix_chem import grad_primitive
from matrix_smith.ring_working_set import prepare_ring_optimization_working_set
import matrix_smith.runtime.gicforge_python as runtime

CASES = json.loads((Path(__file__).parent /
    'fixtures/ring_working_set/optimization_complement_regressions.json').read_text())['cases']


def explicit_family(domains, *, coords, atomic_numbers, requested_model):
    builder = (runtime._cyclic_triangular_flap_coordinates
               if requested_model == 'triangular_flap' else runtime._cyclic_charm_coordinates)
    rows = []
    for domain in domains:
        rows.extend(builder(domain.atoms, coords=coords, prefix='RPck', start=len(rows)+1,
                            diagnostic='EXPLICIT_FAMILY_COMPARISON'))
    return rows


def build(case, family, monkeypatch, *, optimize=True):
    monkeypatch.setattr(runtime, '_ring_puckering_block', explicit_family)
    return runtime.build_gicforge_python_model(
        case['symbols'], np.array(case['coordinates_angstrom']),
        topology_bonds=case['bonds'], primitive_fallback=True,
        ring_puckering_model=family, ring_optimization=optimize,
    )


def normalized_rows(model, q):
    B = np.array([sum(w*grad_primitive(p,q).ravel() for w,p in c.terms)
                  for c in model.coordinates])
    return B / np.linalg.norm(B, axis=1)[:,None]


@pytest.mark.parametrize('case', CASES, ids=lambda c:c['chembl_id'])
@pytest.mark.parametrize('family', ['triangular_flap','charm'])
def test_automatic_complement_qualifies_frozen_molecular_geometries(case, family, monkeypatch):
    base = build(case, family, monkeypatch, optimize=False)
    model = build(case, family, monkeypatch)
    assert tuple(c for c in model.coordinates if c.type_index==15) == tuple(
        c for c in base.coordinates if c.type_index==15)
    assert model.target_rank == base.target_rank
    assert model.coordinates_angstrom == base.coordinates_angstrom
    audit = model.diagnostics['ring_optimization_working_set']
    assert audit['molecular_primitive_completion_used']
    assert audit['maximum_condition'] == 1000
    assert audit['relative_rank_tolerance'] == 1e-7
    names = model.to_definition().names
    assert len({n.casefold() for n in names}) == len(names)
    assert all(n.isalnum() for n in names)
    for key in ['coordinates_angstrom','reconstructed_coordinates_angstrom']:
        q=np.array(case[key]);rows=normalized_rows(model,q)
        sv=np.linalg.svd(rows,compute_uv=False)
        assert np.count_nonzero(sv>1e-7)==model.target_rank
        assert sv[0]/sv[model.target_rank-1] <=1000
        again=prepare_ring_optimization_working_set(
            model,q,rings=case['rings'],topology_bonds=case['bonds'])
        assert again.model.coordinates == model.coordinates


@pytest.mark.parametrize('name', ['CHEMBL1171837','CHEMBL1276308'])
def test_linear_link_complement_is_intrinsic_and_rigid_motion_invariant(name,monkeypatch):
    case=next(c for c in CASES if c['chembl_id']==name)
    model=build(case,'triangular_flap',monkeypatch)
    assert model.diagnostics['ring_optimization_working_set']['linear_links']
    assert all(p.ref or len(p.atoms)==4 for c in model.coordinates
               for _,p in c.terms if p.kind=='linear_bend')
    q=np.array(case['coordinates_angstrom']);rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    before=np.linalg.svd(normalized_rows(model,q),compute_uv=False)
    after=np.linalg.svd(normalized_rows(model,q@rotation+[2.,-3.,5.]),compute_uv=False)
    assert np.allclose(before,after,atol=1e-10,rtol=1e-9)
    rows=normalized_rows(model,q);centered=q-q.mean(0)
    rotations=np.column_stack([np.cross(np.broadcast_to(axis,q.shape),centered).ravel()
                               for axis in np.eye(3)])
    assert np.max(abs(rows@rotations))<1e-8
