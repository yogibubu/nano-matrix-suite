"""Frozen contact catalogue regressions shared with the GDV/MRCC ports."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from matrix_oracle.special_primitives import contact_chart_primitives
from matrix_smith.models import GICDefinition,GICPrimitive,FrozenGIC
from matrix_smith.minimum_domain_conditioning import _internal_gic_indices,_selected_support_slots


def catalogue(xyz,edges,left,right,split):
    n=len(xyz)
    fragments=(NS(atoms=tuple(range(1,split+1))),NS(atoms=tuple(range(split+1,n+1))))
    contact=NS(endpoint_a=NS(kind='ATOM',identifier=str(left)),endpoint_b=NS(kind='ATOM',identifier=str(right)))
    return tuple(contact_chart_primitives(contact,fragments,edges,np.asarray(xyz,dtype=float)))


@pytest.mark.parametrize('family,function,atoms,mode',[('LINEAR_BEND','L',(1,2,3),-1),('OUT_OF_PLANE','U',(1,2,3,4),0)])
def test_contact_role_is_disjoint_from_immutable_internal_rows(family,function,atoms,mode):
    p=GICPrimitive('P1','P1',family,function,atoms,mode=mode,refs=('PSEUDOBOND_CONTACT_SUPPORT','F001','F002'))
    internal=GICPrimitive('P2','P2',family,function,atoms,mode=mode)
    gics=tuple(FrozenGIC(f'Q{i}',f'Q{i}',q.family,'A',q.identifier,'',((q.identifier,1.),)) for i,q in enumerate((p,internal)))
    definition=GICDefinition('TEST','C1',False,2,2,2,((0.,0.,0.),)*4,(p,internal),gics)
    assert _selected_support_slots(definition)==(0,)
    assert _internal_gic_indices(definition)==(1,)


def test_fully_linear_frame_uses_only_three_atom_l_convention():
    pool=catalogue([[1.3*i,0,0] for i in range(6)],[(1,2),(2,3),(4,5),(5,6)],3,4,3)
    bends=[p for p in pool if p.kind=='linear_bend']
    assert bends and all(not p.ref for p in bends)
    assert {p.mode for p in bends}=={-1,-2}
    assert not any(p.kind=='out_of_plane' for p in pool)


def test_all_transverse_gauges_are_retained_as_complete_pairs():
    pool=catalogue([[0,0,-1.2],[0,0,0],[0,0,1.2],[0,0,4],[1,0,5],[-1,.5,5]],
                   [(1,2),(2,3),(4,5),(4,6)],3,4,3)
    bends=[p for p in pool if p.kind=='linear_bend']
    groups={}
    for p in bends:groups.setdefault((p.atoms,p.ref),set()).add(p.mode)
    assert groups and all(modes=={-1,-2} for modes in groups.values())
    assert len({ref for atoms,ref in groups if ref})>=2


def test_smooth_u_pool_exceeds_the_retired_23_row_catalogue():
    xyz=np.array([[0,0,0],[.8,0,.6],[-.8,0,.6],[2.8,0,1.8],[3.5,.7,1.2],[3.5,-.7,1.2]])
    pool=catalogue(xyz,[(1,2),(1,3),(4,5),(4,6)],2,4,3)
    assert len(pool)>23
    out=[p for p in pool if p.kind=='out_of_plane']
    assert out
    for p in out:
        origin=xyz[p.atoms[0]]
        normal=np.cross(xyz[p.atoms[1]]-origin,xyz[p.atoms[2]]-origin)
        target=xyz[p.atoms[3]]-origin
        denom=np.linalg.norm(normal)*np.linalg.norm(target)
        assert denom>1.e-12
        assert abs(normal@target)<(1.-1.e-12)*denom
