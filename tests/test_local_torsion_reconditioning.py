from dataclasses import replace
import numpy as np
import pytest
from matrix_smith.models import GICDefinition,GICPrimitive,FrozenGIC
from matrix_smith.local_torsion import build_local_torsion_section
from matrix_smith.local_torsion_reconditioning import recondition_local_torsion_section
from matrix_smith.evaluation import build_gic_b_matrix,evaluate_gic_values


def chain(count=4):
    x=np.array([[0.,0.,0.],[1.4,0.,0.],[2.,1.2,0.],[3.1,1.6,.9],[3.9,.8,1.4]])[:count]
    primitives=[]
    for function,size,family in [('R',2,'STRETCH'),('A',3,'BEND'),('D',4,'TORSION')]:
        for i in range(count-size+1):
            primitives.append(GICPrimitive(f'p{len(primitives)}','local',family,function,tuple(range(i+1,i+1+size))))
    gics=tuple(FrozenGIC(f'q{i}','local',p.family,'',p.identifier,'NONE',((p.identifier,1.),)) for i,p in enumerate(primitives))
    n=3*count-6
    return x,np.arange(count)+1.,GICDefinition('test','C1',False,n,n,len(primitives),tuple(map(tuple,x)),tuple(primitives),gics)


@pytest.mark.parametrize('count',[4,5])
def test_exact_phases_and_physical_tangent_are_preserved(tmp_path,count):
    x,m,d=chain(count);source=build_local_torsion_section(d,x,m)
    # Distort only the coordinate scale, not the underlying physical subspace.
    gics=list(source.definition.gics)
    i=source.sam_indices[0]
    gics[i]=replace(gics[i],coefficients=tuple((key,1.e7*v) for key,v in gics[i].coefficients))
    source=replace(source,definition=replace(source.definition,gics=tuple(gics)))
    result,audit=recondition_local_torsion_section(source,x)
    assert audit['reconditioned_augmented_condition']<audit['original_augmented_condition']/100
    assert [source.definition.gics[i] for i in source.torsion_indices]==[result.definition.gics[i] for i in result.torsion_indices]
    b=np.array(build_gic_b_matrix(result.definition,coordinates_angstrom=x).rows)
    w=np.repeat(m,3)
    np.testing.assert_allclose((b[list(result.sam_indices)]/w)@b[list(result.torsion_indices)].T,0,atol=2.e-12)
    np.testing.assert_allclose((b[list(result.sam_indices)]/w)@b[list(result.sam_indices)].T,np.eye(len(result.sam_indices)),atol=2.e-12)
    q=np.zeros(d.rank);q[list(result.sam_indices)]=.005
    y,_,_=result.realization(tmp_path)(q)
    old0=np.array(evaluate_gic_values(source.definition,coordinates_angstrom=x))
    old1=np.array(evaluate_gic_values(source.definition,coordinates_angstrom=y))
    np.testing.assert_allclose((old1-old0)[list(source.torsion_indices)],0,atol=4.e-12)


def test_nonfinite_geometry_is_rejected():
    x,m,d=chain();s=build_local_torsion_section(d,x,m)
    with pytest.raises(ValueError,match='finite'):
        recondition_local_torsion_section(s,np.full_like(x,np.nan))
