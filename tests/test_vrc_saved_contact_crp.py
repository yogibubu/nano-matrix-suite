import json
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize('state', ['spin', 'zero-spin'])
def test_saved_methyl_water_cli_contact_crp_agrees_between_hosts(state):
    # Unmodified CLI exports from the archived CH3 + H2O quadratures on
    # Oracle and Mac Studio at d84c4ca37. This test only reads those exports.
    fixtures = Path(__file__).with_name('fixtures') / 'vrc' / 'methyl_water_contact_crp'
    reports = {
        host: json.loads((fixtures / f'{host}-{state}.json').read_text())
        for host in ('oracle', 'mac-studio')
    }
    contact_ids = ('ABSTRACTION:000002:000001', 'ABSTRACTION:000002:000007')
    for host, report in reports.items():
        assert report['schema'] == 'matrix.vrc.resolved-result.v1'
        assert report['replicate_crp_axes'] == ['replicate', 'j', 'energy_cm']
        assert report['energy_cm'] == [50., 150., 300.]
        assert report['j'] == [0, 1, 2, 3]
        assert report['provenance']['selection_seed'] == 37
        assert report['provenance']['production_seed'] == 38

        contacts = report['contact_crp']
        assert set(contacts) == set(contact_ids)
        assert all(entry['channel_id'] == 'OH-donor-test' for entry in contacts.values())
        counts = np.asarray([contacts[contact]['replicate_crp'] for contact in contact_ids])
        totals = np.asarray(report['replicate_crp'])
        assert counts.shape == (2, 3, 4, 3)
        assert totals.shape == (3, 4, 3)
        assert np.all(counts.sum(axis=(2, 3)) > 0)
        np.testing.assert_allclose(
            counts.sum(axis=0), totals, rtol=1e-12, atol=1e-12, equal_nan=False,
            err_msg=f'{host} {state}: contact sum for each replica and (J, E) cell',
        )

    oracle, mac = reports['oracle'], reports['mac-studio']
    assert (oracle['provenance']['selected_surface_indices'] ==
            mac['provenance']['selected_surface_indices'])
    for contact in contact_ids:
        np.testing.assert_allclose(
            mac['contact_crp'][contact]['replicate_crp'],
            oracle['contact_crp'][contact]['replicate_crp'],
            rtol=1e-10, atol=1e-12, equal_nan=False,
            err_msg=f'{state}: cross-host counts for {contact} by replica and (J, E) cell',
        )
    np.testing.assert_allclose(
        mac['replicate_crp'], oracle['replicate_crp'], rtol=1e-10, atol=1e-12, equal_nan=False,
        err_msg=f'{state}: cross-host totals by replica and (J, E) cell',
    )
