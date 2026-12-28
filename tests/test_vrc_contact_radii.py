from types import SimpleNamespace
import numpy as np
import pytest
from matrix_kinetics.vrc_tst import PivotFacet
from matrix_kinetics.vrc_contact_radii import independent_radius_candidates


def binding():
    facets = tuple(PivotFacet((float(i),0.,0.),(0.,0.,0.),4.) for i in range(3))
    return SimpleNamespace(surfaces=(facets,), provenance={'attachment_records':[
        dict(facet_index=0,symmetry_orbit_id='a'),
        dict(facet_index=1,symmetry_orbit_id='a'),
        dict(facet_index=2,symmetry_orbit_id='b')]},
        domain_scores_cartesian=lambda x:np.array([[2.5,2.5,2.5]]))


def test_independent_complete_unions_preserve_exact_orbits_and_baseline():
    b=binding();sf,a=independent_radius_candidates(b,[2.,3.],support=lambda s:True)
    assert sf[0]==b.surfaces[0] and len(sf)==5
    assert a['facet_orbit_indices']==[0,0,1]
    assert {tuple(f.radius_angstrom for f in s) for s in sf[1:]}=={
        (2.,2.,2.),(2.,2.,3.),(3.,3.,2.),(3.,3.,3.)}


def test_union_enclosure_and_support_are_independent_gates():
    b=binding();sf,a=independent_radius_candidates(b,[2.,3.],
        enclosed_coordinates=np.zeros((1,3,3)),
        support=lambda s:s[0].radius_angstrom==3.)
    assert len(sf)==3
    assert not a['candidates'][0]['encloses_references']
    assert not a['candidates'][1]['surface_support_pass']
    assert a['accepted_count']==2


def test_invalid_radius_grids_cannot_generate_flux_candidates():
    for grid in [[2.,1.],[0.,1.],[1.,float('nan')]]:
        with pytest.raises(ValueError):
            independent_radius_candidates(binding(),grid,support=lambda s:True)


def test_baseline_cannot_bypass_the_same_basin_enclosure_gate_as_trials():
    b=binding()
    b.domain_scores_cartesian=lambda x:np.array([[4.1,4.1,4.1]])
    with pytest.raises(ValueError,match='baseline capture surface'):
        independent_radius_candidates(b,[4.,5.],support=lambda s:True,
                                       enclosed_coordinates=np.zeros((1,3,3)))


def test_surface_process_map_preserves_order_and_values():
    from matrix_kinetics.qualified_capture import _process_surface_map
    pytest.importorskip('joblib')
    values = [3, 1, 2]
    assert _process_surface_map(lambda x:x*x, values, workers=2) == [9, 1, 4]


def test_process_and_thread_surface_selection_give_identical_flux():
    from functools import partial
    from matrix_kinetics.qualified_capture import _process_surface_map
    from matrix_kinetics.vrc_resolved import variational_resolved_flux
    from matrix_kinetics.vrc_tst import RigidFragment, CanonicalVRC
    pytest.importorskip('joblib')
    atom=RigidFragment([[0.,0.,0.]],[12.])
    rotor=RigidFragment([[-.5,0.,0.],[.5,0.,0.]],[12.,12.])
    engine=CanonicalVRC(atom, rotor, lambda x: -.01/np.linalg.norm(x[:,1:].mean(axis=1)-x[:,0],axis=1)**6,
                        potential_id='independent-radius-process-test',rotationally_invariant=True)
    surfaces=[(PivotFacet((0.,0.,0.),(0.,0.,0.),r),) for r in (2.,3.,4.)]
    kw=dict(reference='separated',seed=5,power=4,replicates=2,shell_order=2)
    energy=np.linspace(0.,100.,9);j=np.arange(4)
    serial=variational_resolved_flux(engine,surfaces,energy,j,**kw)
    parallel=variational_resolved_flux(engine,surfaces,energy,j,
        surface_map=partial(_process_surface_map,workers=2),**kw)
    np.testing.assert_array_equal(serial.crp,parallel.crp)
    np.testing.assert_array_equal(serial.replicate_crp,parallel.replicate_crp)
    assert serial.provenance['selected_surface_indices']==parallel.provenance['selected_surface_indices']


def test_refined_pivots_join_radius_family_without_losing_flux_or_channel_mapping():
    from matrix_kinetics.qualified_capture import _append_refined_surfaces
    from matrix_kinetics.vrc_domains import ContactDomainPartition
    from matrix_kinetics.vrc_resolved import variational_resolved_flux
    from matrix_kinetics.vrc_tst import CanonicalVRC, RigidFragment
    atom = RigidFragment([[0.,0.,0.]],[12.])
    rotor = RigidFragment([[-.5,0.,0.],[.5,0.,0.]],[12.,12.])
    owner = ContactDomainPartition(('contact',),('capture',))
    engine = CanonicalVRC(atom,rotor,lambda x:np.zeros(len(x)),
        potential_id='combined-radius-pivot-test',rotationally_invariant=True,domain_partition=owner)
    baseline = (PivotFacet((0.,0.,0.),(0.,0.,0.),3.),)
    radial = (baseline,(PivotFacet((0.,0.,0.),(0.,0.,0.),4.),))
    pivot = (PivotFacet((0.,0.,0.),(.2,0.,0.),1.5),)
    refined_owner = ContactDomainPartition(('contact:0',),('capture',))
    metadata = (None,(refined_owner,(0,)))
    combined, mapped, proposals = _append_refined_surfaces(radial,(baseline,pivot),
        metadata,({'temperature_K':300.},),1)
    assert combined[:len(radial)] == radial and mapped[-1] == metadata[-1]
    assert len(proposals) == 1
    kw = dict(reference='separated',seed=17,power=4,replicates=2,shell_order=2,
        retain_contact_contributions=True)
    energy = np.linspace(0.,100.,9);j = np.arange(12)
    old = variational_resolved_flux(engine,radial,energy,j,**kw)
    new = variational_resolved_flux(engine,combined,energy,j,surface_metadata=mapped,**kw)
    selected = np.array(new.provenance['selected_surface_indices'])
    assert np.any(selected == len(radial)), 'refined geometry must participate in the E,J minimum'
    retained = selected < len(radial)
    np.testing.assert_array_equal(new.replicate_crp[:,retained],old.replicate_crp[:,retained])
    np.testing.assert_allclose(new.replicate_contact_crp.sum(1),new.replicate_crp,rtol=1e-14,atol=0.)
    # A proposal already in the radius family must not be added or relabeled.
    duplicate, _, evidence = _append_refined_surfaces(radial,(baseline,radial[1]),metadata,
        ({'temperature_K':300.},),1)
    assert duplicate == radial and not evidence


def test_combined_surface_family_rejects_misaligned_baselines_and_metadata():
    from matrix_kinetics.qualified_capture import _append_refined_surfaces
    base = (PivotFacet((0.,0.,0.),(0.,0.,0.),3.),)
    other = (PivotFacet((0.,0.,0.),(0.,0.,0.),4.),)
    with pytest.raises(ValueError,match='same baseline'):
        _append_refined_surfaces((base,),(other,),None,(),1)
    with pytest.raises(ValueError,match='aligned'):
        _append_refined_surfaces((base,),(base,other),(None,),({},),1)
