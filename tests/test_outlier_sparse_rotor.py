"""Sparse targeted diagnostics preserve the established dense LOCK operator."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from matrix_rovib.contracted_rovib import (ContractedRovibModel,ContractedVibrationalState,
    ContractedVibrationalCoupling,solve_contracted_rovib)
from matrix_rovib.native_rotor import NativeRotorParameters


@pytest.mark.parametrize('J',[0,1,3])
def test_sparse_matches_independent_dense_coupled_rotor(J):
    root=Path(__file__).resolve().parents[1]/'docs/reports/h2co_native_vci_20261031'
    spec=importlib.util.spec_from_file_location('outlier_sparse',root/'outlier_sparse.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    states=tuple(ContractedVibrationalState(str(i),float(e),NativeRotorParameters(10000+100*i,6000-30*i,4000+20*i),'A')
        for i,e in enumerate((0,5000,13000)))
    couplings=(ContractedVibrationalCoupling(0,1,30.,'Coriolis',(0,),12.),
        ContractedVibrationalCoupling(1,2,-15.,'Coriolis',(1,),7.),
        ContractedVibrationalCoupling(0,2,23.,'Coriolis',(2,),-4.),
        ContractedVibrationalCoupling(0,2,5.,'scalar'),
        ContractedVibrationalCoupling(1,1,.002,'quartic',(0,1,2,0)))
    model=ContractedRovibModel(states,couplings)
    sparse=module.sparse_hamiltonian(model,J)
    dense=solve_contracted_rovib(model,j_values=[J]).blocks[0]
    expected=dense.energies_MHz/29979.2458
    np.testing.assert_allclose(sparse.toarray(),sparse.toarray().conj().T,atol=1e-13)
    np.testing.assert_allclose(sparse@dense.vectors,dense.vectors*expected,atol=1e-12)
    np.testing.assert_allclose(np.linalg.eigvalsh(sparse.toarray()),expected,atol=1e-12)
