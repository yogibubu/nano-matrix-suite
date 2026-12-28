"""Paired-window stopping must include intensities, branching and waiting times."""
from complete_fixed_reference_windows import observable_checks


def test_every_observable_can_prevent_automatic_acceptance():
    row=dict(photon_profile_tv=0.,maximum_branching_tv=0.,
        cold_rates=dict(relative_l1=0.),hot_rates=dict(relative_l1=0.),
        resolved_photons_per_preparation=dict(relative_change=0.),
        mean_time_until_terminal_or_unresolved_s=dict(relative_change=0.))
    assert observable_checks(dict(models=[row,row]),.005)
    for key in ('photon_profile_tv','maximum_branching_tv'):
        assert not observable_checks(dict(models=[row,{**row,key:.006}]),.005)
    for key in ('cold_rates','hot_rates'):
        assert not observable_checks(dict(models=[row,{**row,key:dict(relative_l1=.006)}]),.005)
    for key in ('resolved_photons_per_preparation','mean_time_until_terminal_or_unresolved_s'):
        assert not observable_checks(dict(models=[row,{**row,key:dict(relative_change=-.006)}]),.005)

    assert not observable_checks(dict(models=[]),.005)
