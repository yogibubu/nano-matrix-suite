"""Explicit retained procedures preserve defaults, provenance and molecular state."""
from pathlib import Path
import numpy as np
import pytest
from matrix_chem.topology.continuous_graph import ContinuousGraph
from matrix_chem.topology.discrete_graph import DiscreteGraph
from matrix_chem import preprocess_to_enriched_xyz
from matrix_chem.topology.snapshot import topology_snapshot_from_xyzin


def test_weak_contact_default_and_retained_choice_are_distinct_and_explicit():
    graph = ContinuousGraph(np.array([[0.,0.,0.],[1.75,0.,0.]]),np.array([6,6]))
    default = DiscreteGraph(graph)
    canonical = DiscreteGraph(graph,transitional_contact_policy='compact-protected')
    retained = DiscreteGraph(graph,transitional_contact_policy='pauling-only')
    assert default.bonds == canonical.bonds == [(0,1)]
    assert default.transitional_contacts == canonical.transitional_contacts == ()
    assert retained.bonds == [] and retained.transitional_contacts == ((0,1),)
    with pytest.raises(ValueError,match='unknown transitional'):
        DiscreteGraph(graph,transitional_contact_policy='automatic')


def test_contact_policy_survives_serialized_reprocessing(tmp_path):
    source=tmp_path/'pair.xyz'
    source.write_text('2\nretained weak-contact reference\nC 0 0 0\nC 1.75 0 0\n')
    first=tmp_path/'first.xyzin';second=tmp_path/'second.xyzin'
    preprocess_to_enriched_xyz(source,first,transitional_contact_policy='pauling-only')
    preprocess_to_enriched_xyz(first,second)
    a,b=map(topology_snapshot_from_xyzin,(first,second))
    assert a['transitional_contact_policy']==b['transitional_contact_policy']=='pauling-only'
    assert a['bonds']==b['bonds']==()
    assert a['transitional_contacts']==b['transitional_contacts']
    assert a['topology_sha256']==b['topology_sha256']


def test_periodic_angle_choice_does_not_change_default():
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    xyz=np.array([[0.,0.,0.],[2.3,0.,0.],[0.,2.3,0.]])
    kwargs=dict(cm5_charges=[.8,-.4,-.4],mayer_bond_orders={(0,1):.7,(0,2):.7})
    default=compile_zaff_seed_model(['Gd','F','F'],xyz,**kwargs)
    canonical=compile_zaff_seed_model(['Gd','F','F'],xyz,periodic_angle_prior='canonical',**kwargs)
    retained=compile_zaff_seed_model(['Gd','F','F'],xyz,periodic_angle_prior='gfnff680',**kwargs)
    assert default==canonical
    assert retained['periodic_angle_prior']=='gfnff680'
    assert retained['angles'][0]['source']=='ZAFF_GFNFF_680_BONDED_CM5_TRANSFER.v1'
    assert default['angles'][0]['source']!=retained['angles'][0]['source']
