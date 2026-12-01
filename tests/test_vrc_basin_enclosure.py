from types import SimpleNamespace
import numpy as np
import pytest
from matrix_kinetics.vrc_basins import discover_rigid_capture_basins


class ToyQualifiedField:
    potential_id='toy-field'
    implementation_id='toy-owner'
    def __call__(self,x):
        center=x[:,3:].mean(1)
        u=x[:,4]-x[:,3];u/=np.linalg.norm(u,axis=1)[:,None]
        return .01*np.sum((center-[3.,0.,0.])**2,axis=1)+.01*(1-u[:,2])-.1


def setup():
    binding=SimpleNamespace(fragment_atoms=((1,2,3),(4,5)),
        domain_scores_cartesian=lambda x:np.linalg.norm(x[:,3]-x[:,0],axis=1)[:,None])
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                [3.1,.1,-.3],[3.1,.1,.7]])
    q=dict(physical_field_qualified=True,potential_id='toy-field',
           implementation_id='toy-owner',conditions={'tested':True})
    return binding,np.array([x,x+np.array([0,0,0])]),q


def test_exact_rigid_census_finds_and_deduplicates_the_known_basin():
    binding,x,q=setup()
    report=discover_rigid_capture_basins(binding,ToyQualifiedField(),x,
        qualification=q,radius_min=1.,radius_max=5.)
    assert report['basin_count']==1
    minimum=report['basins'][0]
    assert abs(minimum['energy_hartree']+.1)<1e-10
    assert minimum['stable'] and minimum['stationary'] and not minimum['boundary']
    geometry=np.array(minimum['geometry_angstrom'])
    assert abs(np.linalg.norm(geometry[4]-geometry[3])-1)<1e-12


def test_unqualified_field_cannot_generate_capture_basins():
    binding,x,q=setup();q['physical_field_qualified']=False
    with pytest.raises(ValueError,match='qualification'):
        discover_rigid_capture_basins(binding,ToyQualifiedField(),x,
            qualification=q,radius_min=1.,radius_max=5.)
