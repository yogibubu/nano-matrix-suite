from types import SimpleNamespace

import numpy as np
import pytest

from matrix_pyscf import mcpdft_points, reference_precision


def test_endpoint_delegates_one_preparation_and_one_force_qualification(monkeypatch):
    calls = []
    mf = SimpleNamespace(converged=True, mo_occ=np.array([2., 1., 0.]))
    mc = SimpleNamespace(
        _scf=mf, mol=SimpleNamespace(topgroup='C1', groupname='C1'),
        converged=True, ncas=1, nelecas=(1, 0), ci=np.ones((1, 1)),
        fcisolver=SimpleNamespace(make_rdm1=lambda *args: np.ones((1, 1))))
    metadata = dict(electronic_reference={'seed': 'fixed'},
                    reference_internal_stability={'internally_stable': True},
                    reference_scf_solver='native')

    def prepare(*args, **kwargs):
        calls.append(('prepare', args, kwargs))
        return mc, metadata

    def qualify(reference):
        assert reference is mc
        calls.append(('forces',))
        return np.array([-1.2, -1.]), np.zeros((2, 1, 3)), dict(gradient_response={})

    monkeypatch.setattr(mcpdft_points, 'prepare_mcpdft_reference', prepare)
    monkeypatch.setattr(reference_precision, 'force_qualified_endpoints', qualify)
    result = mcpdft_points.mcpdft_endpoint_point(
        ['H'], [[0., 0., 0.]], basis='fixed-basis', charge=0, multiplicity=2,
        active_orbitals=1, active_electrons=1, ontop_functional='tBP86',
        checkpoint='restart.chk', electronic_reference_checkpoint='source.chk',
        electronic_reference_sha256='fixed-digest', processors=3)
    assert [c[0] for c in calls] == ['prepare', 'forces']
    assert calls[0][2]['checkpoint'] == 'restart.chk'
    assert calls[0][2]['electronic_reference_sha256'] == 'fixed-digest'
    assert calls[0][2]['processors'] == 3
    assert result['energy_pdft_hartree'] == -1.2
    assert result['reference_internal_stability'] == metadata['reference_internal_stability']
    assert result['electronic_reference'] == metadata['electronic_reference']


def test_failed_force_qualification_is_not_exported(monkeypatch):
    mc = SimpleNamespace(_scf=object(), mol=object())
    monkeypatch.setattr(mcpdft_points, 'prepare_mcpdft_reference',
                        lambda *args, **kwargs: (mc, {}))

    def fail(reference):
        raise RuntimeError('unqualified force')

    monkeypatch.setattr(reference_precision, 'force_qualified_endpoints', fail)
    with pytest.raises(RuntimeError, match='unqualified force'):
        mcpdft_points.mcpdft_endpoint_point(
            ['H'], [[0., 0., 0.]], basis='fixed-basis', charge=0,
            multiplicity=2, active_orbitals=1, active_electrons=1,
            ontop_functional='tBP86')
