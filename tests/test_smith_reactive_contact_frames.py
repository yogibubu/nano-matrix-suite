"""General reactive-graph contact completion and automatic symmetric TS charts."""
import numpy as np
import pytest
from matrix_chem.contact_primitives import _reactive_contact_frame_atoms
from matrix_smith import (write_reaction_path_build_sections_from_cartesian,
    build_gic_b_matrix,build_eckart_constrained_gic_chart,evaluate_gic_values)


def graph(edges,n):
    result={i:set() for i in range(1,n+1)}
    for a,b in edges:result[a].add(b);result[b].add(a)
    return result


def test_completion_uses_declared_graph_and_keeps_whole_local_symmetry_shell():
    x=np.array([[0.,0.,0.],[0.,0.,1.],[0.,0.,-1.],
                [1.,0.,-2.],[-.5,.866,-2.],[-.5,-.866,-2.]])
    edges=[(1,2),(1,3),(3,4),(3,5),(3,6)]
    assert set(_reactive_contact_frame_atoms(1,2,(1,),graph(edges,6),x))=={1,3,4,5,6}
    # No declared supporting arm: a remote noncollinear atom is not sufficient.
    assert _reactive_contact_frame_atoms(1,2,(1,),graph([(1,2)],6),x)==(1,)
    # A finite existing local frame needs no replacement.
    assert _reactive_contact_frame_atoms(1,2,(1,4),graph(edges,6),x)==(1,4)


def test_nearly_linear_frame_uses_same_angular_threshold_as_primitive_generator():
    x=np.array([[0.,0.,0.],[0.,0.,1.],[.01,0.,-1.],
                [1.,0.,-2.],[0.,1.,-2.]])
    edges=[(1,2),(1,3),(3,4),(3,5)]
    assert set(_reactive_contact_frame_atoms(1,2,(1,3),graph(edges,5),x))=={1,3,4,5}


def test_completion_is_bounded_and_does_not_rescue_wholly_linear_side():
    x=np.array([[0.,0.,0.],[0.,0.,1.],[0.,0.,-1.],
                [0.,0.,-2.],[0.,0.,-3.],[1.,0.,-4.]])
    edges=[(1,2),(1,3),(3,4),(4,5),(5,6)]
    assert _reactive_contact_frame_atoms(1,2,(1,),graph(edges,6),x)==(1,)
    x[4,0]=1.
    assert set(_reactive_contact_frame_atoms(1,2,(1,),graph(edges,6),x))=={1,3,4,5}
    cyclic=graph([*edges,(2,3)],6)
    assert set(_reactive_contact_frame_atoms(1,2,(1,),cyclic,x))=={1,3,4,5}


@pytest.mark.parametrize('length,angle',[(1.3,.4),(2.1,1.2)])
def test_completion_is_rigid_motion_and_numbering_equivariant(length,angle):
    x=np.array([[0.,0.,0.],[0.,0.,length],[0.,0.,-1.],[1.,0.,-1.],[0.,1.,-1.]])
    edges=[(1,2),(1,3),(3,4),(3,5)];permutation=np.array([3,0,4,1,2])
    rotation=np.array([[np.cos(angle),-np.sin(angle),0.],[np.sin(angle),np.cos(angle),0.],[0.,0.,1.]])
    y=(x@rotation+np.array([2.,-3.,4.]))[permutation]
    inverse=np.argsort(permutation)+1
    moved=[(int(inverse[a-1]),int(inverse[b-1])) for a,b in edges]
    result=_reactive_contact_frame_atoms(int(inverse[0]),int(inverse[1]),(int(inverse[0]),),graph(moved,5),y)
    assert {int(permutation[a-1])+1 for a in result}=={1,3,4,5}


X=np.array([[0.,0.,1.390349911557],[0.,0.,0.],
            [1.043429531199,0.,-.315606519998],
            [-.521714765600,.903636481077,-.315606519998],
            [-.521714765600,-.903636481077,-.315606519998],
            [0.,0.,2.263128584058]])


@pytest.mark.parametrize('variant',['original','rotated','permuted'])
def test_automatic_c3v_transfer_chart_has_full_rank_and_frozen_oracle_sources(tmp_path,variant):
    x=X.copy();symbols=np.array(['H','C','H','H','H','H']);mass=np.array([1.,12.,1.,1.,1.,1.])
    if variant=='rotated':
        from scipy.spatial.transform import Rotation
        x=x@Rotation.from_rotvec([.2,-.4,.7]).as_matrix()+[2.,-1.,3.]
    if variant=='permuted':
        p=[5,3,1,0,4,2];x=x[p];symbols=symbols[p];mass=mass[p]
    source=tmp_path/'transfer.xyz';target=tmp_path/'transfer.xyzin'
    source.write_text('6\nCommon C3v channel\n'+'\n'.join(a+' '+' '.join(map(str,r)) for a,r in zip(symbols,x))+'\n')
    d=write_reaction_path_build_sections_from_cartesian(source,target,symmetry_group='C3v')
    assert d.point_group=='C3v' and d.rank==d.target_rank==len(d.gics)==12
    B=np.array(build_gic_b_matrix(d,coordinates_angstrom=x).rows)
    assert np.linalg.matrix_rank(B,tol=1e-9)==12
    assert all(p.function not in {'L','U','SYCART'} for p in d.primitives)
    assert any('UNBOUND_TERMS=0' in message for message in d.semantic_diagnostics)
    for axis in np.eye(3):
        np.testing.assert_allclose(B@np.tile(axis,6),0.,atol=2e-9)
        np.testing.assert_allclose(B@np.cross(axis,x-x.mean(axis=0)).ravel(),0.,atol=2e-9)
    chart=build_eckart_constrained_gic_chart(d,x,mass,tolerance=2e-12)
    delta=np.random.default_rng(918).normal(0.,2e-4,12)
    y=chart.geometry_at_displacement_angstrom(delta)
    np.testing.assert_allclose(evaluate_gic_values(d,coordinates_angstrom=y)-chart.reference_values,delta,atol=3e-12)


@pytest.mark.parametrize('symbols,x,group',[
    (['H','N','H','H','H'],[[0,0,1.3],[0,0,0],[.9,0,-.35],[-.9,0,-.35],[0,0,2.2]],'C2v'),
    (['H','O','H','H'],[[0,0,1.2],[0,0,0],[.9,0,-.3],[0,0,2.1]],'Cs'),
])
def test_other_transfer_graphs_close_with_regular_internal_frames(tmp_path,symbols,x,group):
    """Synthetic geometries test chart construction, not stationary PES points."""
    x=np.array(x,float);source=tmp_path/'other.xyz';target=tmp_path/'other.xyzin'
    source.write_text(str(len(x))+'\nGeneric transfer chart\n'+'\n'.join(a+' '+' '.join(map(str,r)) for a,r in zip(symbols,x))+'\n')
    d=write_reaction_path_build_sections_from_cartesian(source,target,symmetry_group=group)
    assert d.rank==d.target_rank==len(d.gics)==3*len(x)-6
    assert all(p.function not in {'L','U','SYCART'} for p in d.primitives)
    assert np.linalg.matrix_rank(np.array(build_gic_b_matrix(d).rows),tol=1e-9)==d.rank
    assert any('UNBOUND_TERMS=0' in message for message in d.semantic_diagnostics)
    # SOOP directions carry ORACLE's frozen reference frame. Use the
    # delivered geometry, which may be rigidly oriented during preprocessing.
    reference=np.asarray(d.reference_coordinates_angstrom)
    chart=build_eckart_constrained_gic_chart(d,reference,np.ones(len(x)),tolerance=2e-12)
    delta=np.random.default_rng(1).normal(0.,1e-4,d.rank)
    y=chart.geometry_at_displacement_angstrom(delta)
    np.testing.assert_allclose(evaluate_gic_values(d,coordinates_angstrom=y)-chart.reference_values,delta,atol=3e-12)
