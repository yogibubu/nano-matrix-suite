"""Exact full X/Y contractions, without an electronic SCF calculation."""
import numpy as np
import pytest


@pytest.mark.parametrize('functional',['PBE','CAM-B3LYP'])
@pytest.mark.parametrize('backend',['python','compiled'])
def test_full_cached_xy_matches_original_pyscf_including_complex_amplitudes(tmp_path,functional,backend,monkeypatch):
    pytest.importorskip('pyscf')
    from scipy.linalg import eigh
    from pyscf import gto,dft,lib,tdscf
    from matrix_pyscf.full_response import cached_full_response_action
    from matrix_pyscf.native_df_exchange import compiled_exchange_module
    module=compiled_exchange_module()
    if backend=='compiled' and (module is None or not hasattr(module,'crossed_exchange')):
        pytest.skip('Optional compiled crossed response extension is not built')
    monkeypatch.setenv('MATRIX_PYSCF_DF_CONTRACTION',backend)
    lib.num_threads(1)
    mol=gto.M(atom='O 0 0 0; H 0 .76 .59; H 0 -.76 .59',basis='sto-3g',verbose=0)
    mf=dft.RKS(mol).density_fit();mf.xc=functional;mf.grids.level=0
    _,mf.mo_coeff=eigh(mf.get_hcore(),mf.get_ovlp())
    mf.mo_occ=np.r_[np.full(5,2.),np.zeros(2)]
    mf.mo_energy=np.r_[np.linspace(-2.,-.3,5),.1,.4];mf.converged=True
    # The factory selects a squared Casida operator for a pure functional;
    # explicitly request the original full X/Y operator in both cases.
    td=tdscf.rks.TDDFT(mf);td.singlet=True;native,diagonal=td.gen_vind()
    accelerated,d,metadata=cached_full_response_action(mf,tmp_path,profile=True)
    np.testing.assert_allclose(d,diagonal,rtol=0,atol=0)
    rng=np.random.default_rng(416);v=rng.normal(size=(3,20))+1j*rng.normal(size=(3,20))
    expected=native(v.real)+1j*native(v.imag)
    np.testing.assert_allclose(accelerated.batch(v),expected,rtol=2e-10,atol=2e-10)
    assert metadata['full_XY'] and not metadata['orbital_truncation']
    assert accelerated.timings['coulomb']>=0 and accelerated.timings['gga']>=0


def test_crossed_exchange_is_the_independent_eri_contraction(tmp_path,monkeypatch):
    from matrix_pyscf import df_tda
    rng=np.random.default_rng(625);factors=rng.normal(size=(7,2,3))
    cache=object.__new__(df_tda.DFCoulombTensor)
    cache.n=6;cache.naux=7;cache.blocksize=3;cache.values=factors.reshape(7,6)
    v=rng.normal(size=(3,2,3))+1j*rng.normal(size=(3,2,3))
    eri=np.einsum('Pib,Pja->ibja',factors,factors)
    expected=np.einsum('ibja,xjb->xia',eri,v)
    np.testing.assert_allclose(cache.apply_crossed_exchange(v,occupied=2,virtual=3),expected,
                               rtol=2e-13,atol=2e-13)
