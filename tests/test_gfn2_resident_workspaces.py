"""Preparation invalidation and ownership of reusable native SCF workspaces."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest
from matrix_gfn2 import GFN2Calculator, build_molecular_basis, load_gfn2_parameters
import matrix_gfn2.basis as bm


def _arguments(numbers=(26, 8, 1)):
    basis=build_molecular_basis(numbers,np.array(((0.,0.,0.),(2.7,.1,.2),(-1.,1.4,.3))),load_gfn2_parameters())
    orbitals=basis.cartesian_orbitals
    signature=tuple((item.angular,item.primitives) for item in orbitals)
    angular,exponents,coefficients,counts=bm._compiled_multipole_basis_native_static(signature)
    left,right=np.tril_indices(len(orbitals))
    return [np.array([o.center_bohr for o in orbitals]),angular.copy(),exponents.copy(),coefficients.copy(),counts.copy(),
        left.astype(np.int32),right.astype(np.int32),bm._compiled_multipole_basis_norms(signature).copy(),np.array((.3,-.5,.2)),1,1]


def _uncached(arguments):
    # Deliberately break reuse; an independent primitive recurrence is already
    # covered by test_gfn2_xtb680_performance.py. This also covers changing keys.
    replacement=_arguments((1,6,8))
    bm._gfn2_native.multipole_pair_batch(*replacement)
    return bm._gfn2_native.multipole_pair_batch(*arguments)


@pytest.mark.parametrize('change',['geometry','origin','norms','pairs','exponents','coefficients','angular','counts','coincident_centers'])
def test_preparation_cache_reuses_only_valid_layout(change):
    native=bm._gfn2_native; args=_arguments()
    native.multipole_pair_batch(*args)
    before=native.multipole_preparation_cache_info()
    if change=='geometry':args[0]+=np.linspace(0.,.03,len(args[0]))[:,None] # splits formerly shared centers
    elif change=='origin':args[8]+=2.
    elif change=='norms':args[7]*=1.01
    elif change=='pairs':args[5],args[6]=args[5][::2].copy(),args[6][::2].copy()
    elif change=='exponents':args[2]*=1.001
    elif change=='coefficients':args[3]*=.997
    elif change=='angular':args[1][0,0]+=1
    elif change=='counts':args[4][:]=np.maximum(1,args[4]-1)
    elif change=='coincident_centers':args[0][:]=0.
    actual=native.multipole_pair_batch(*args)
    after=native.multipole_preparation_cache_info()
    if change in ('origin','norms'):
        assert after['builds']==before['builds'];assert after['hits']==before['hits']+1
    else:assert after['builds']==before['builds']+1
    expected=_uncached(args)
    for a,b in zip(actual,expected):np.testing.assert_array_equal(a,b)


def test_geometry_changes_preserve_shared_centers_but_recompute_integrals():
    args=_arguments();native=bm._gfn2_native
    original=native.multipole_pair_batch(*args)
    before=native.multipole_preparation_cache_info()
    # Move one entire atom's shell centers; preserve all center coincidences.
    moved=args[0][:,0]==0.
    args[0][moved,1]+=.04
    result=native.multipole_pair_batch(*args)
    after=native.multipole_preparation_cache_info()
    assert after['hits']==before['hits']+1
    assert any(not np.array_equal(a,b) for a,b in zip(original,result))
    for a,b in zip(result,_uncached(args)):np.testing.assert_array_equal(a,b)


def test_preparation_is_owned_by_calling_thread():
    barrier=Barrier(2)
    def work(numbers):
        args=_arguments(numbers);native=bm._gfn2_native
        native.multipole_pair_batch(*args);before=native.multipole_preparation_cache_info()
        barrier.wait(timeout=20)
        native.multipole_pair_batch(*args)
        after=native.multipole_preparation_cache_info()
        return after['builds']-before['builds'],after['hits']-before['hits']
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(work,[(26,8,1),(1,6,8)]))
    assert results==[(0,1),(0,1)]


@pytest.mark.parametrize('cycles',[1,2,12])
@pytest.mark.parametrize('electrons,multiplicity,temperature',[(8,1,0.),(7,2,300.),(8,1,70000.),(0,1,0.)])
def test_resident_buffers_preserve_returned_states_across_calls(cycles,electrons,multiplicity,temperature):
    calc=GFN2Calculator(('O','H','H'))
    state=calc.evaluate(np.array(((0.,0.,0.),(.9572,.1,.08),(-.239987,.927297,-.03))),retain_orbitals=True).orbital_state
    context=calc._active_native_context
    initial=(state.coefficients*(state.alpha_occupations+state.beta_occupations))@state.coefficients.T
    options=dict(electrons=electrons,multiplicity=multiplicity,temperature_kelvin=temperature,
        wavefunction_tolerance=1e-12,energy_tolerance=1e-12,maximum_cycles=cycles,mixer_tolerance=1e-12)
    result=context.resident_diis(initial,**options)
    saved=[np.array(a,copy=True) if isinstance(a,np.ndarray) else a for a in result]
    for other in (initial+.0001*np.eye(len(initial)),initial.copy()):context.resident_diis(other,**options)
    for actual,expected in zip(result,saved):
        if isinstance(actual,np.ndarray):np.testing.assert_array_equal(actual,expected)
        else:assert actual==expected
    density,coefficients,occupations=result[1],result[3],result[4]
    np.testing.assert_allclose(density,(coefficients*occupations)@coefficients.T,atol=5e-14,rtol=5e-14)
    np.testing.assert_array_equal(density,density.T)
    for left,right in ((1,6),(1,7),(3,5)):
        assert not np.shares_memory(result[left],result[right])


def test_incremental_diis_gram_matches_full_history_through_evictions(tmp_path):
    """Compile the actual small helper and compare to fresh full dot products.

    This exercises history eviction and nearly dependent residuals even when
    a molecular SCF converges before its eight-vector history fills.
    """
    from pathlib import Path
    import shutil
    import subprocess
    compiler=shutil.which('c++')
    if compiler is None:pytest.skip('a C++ compiler is needed for native DIIS history qualification')
    source=(Path(bm.__file__).parent/'_gfn2_native.cpp').read_text()
    solve=source[source.index('bool solve_small_dense_system('):source.index('void dense_commutator_residual(')]
    helper=source[source.index('struct ResidentDIISGram {'):source.index('double native_tblite_mixer_rms(')]
    main=r'''
int main() {
    std::mt19937_64 random(9127);
    std::uniform_real_distribution<double> uniform(-1.0,1.0);
    for(int trial=0;trial<80;++trial) {
        ResidentDIISGram cached;
        std::vector<std::vector<double>> errors,focks;
        std::vector<double> seed(64);
        for(auto& x:seed)x=uniform(random);
        for(int step=0;step<32;++step) {
            std::vector<double> error(64),fock(64);
            for(int i=0;i<64;++i) {
                error[i]=trial%3==0 ? 0.0 : trial%3==1 ? seed[i]+1.e-10*uniform(random) : uniform(random);
                fock[i]=uniform(random);
            }
            errors.push_back(error);focks.push_back(fock);
            if(errors.size()>8){errors.erase(errors.begin());focks.erase(focks.begin());}
            cached.append(errors);
            ResidentDIISGram full;full.size=errors.size();
            for(int i=0;i<full.size;++i)for(int j=0;j<full.size;++j) {
                double product=0.;for(int k=0;k<64;++k)product+=errors[i][k]*errors[j][k];
                full.values[8*i+j]=product;
                if(cached.values[8*i+j]!=product)return 1;
            }
            std::vector<double> actual,expected;
            resident_diis_fock(focks,cached,actual);resident_diis_fock(focks,full,expected);
            if(actual!=expected)return 2;
        }
    }
    return 0;
}
'''
    cpp=tmp_path/'history.cpp';exe=tmp_path/'history'
    cpp.write_text('#include <array>\n#include <vector>\n#include <cmath>\n#include <algorithm>\n#include <numeric>\n#include <random>\n'+solve+helper+main)
    subprocess.run([compiler,'-std=c++17','-O2',str(cpp),'-o',str(exe)],check=True,capture_output=True,text=True)
    subprocess.run([str(exe)],check=True,capture_output=True,text=True)
