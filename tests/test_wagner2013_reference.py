"""Published Fortran regression and independent numerical barrier action."""
import sys,zipfile,subprocess
from pathlib import Path
import numpy as np
import pytest
from scipy.special import expit
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmarks/clary_tunneling'))
from wagner2013_reference import (
    evaluate,REFERENCE_ARCHIVE,reference_source,reference_compiler,AUTHOR_KCAL_PER_CM,
)
from matrix_kinetics.path_continuation import finite_action
from matrix_kinetics.advanced_tunneling import kinetic_scale_cm


def test_all_606_published_example_rows_are_reproduced(tmp_path):
    with zipfile.ZipFile(REFERENCE_ARCHIVE) as archive:
        data=archive.read('paprob1.dat').decode();expected=archive.read('paprob1.out').decode()
    executable=tmp_path/'paprob1'
    subprocess.run([*reference_compiler(),'-O2','-std=legacy',str(reference_source()),'-o',str(executable)],check=True,capture_output=True)
    observed=subprocess.run([str(executable)],input=data,capture_output=True,text=True,check=True).stdout
    def rows(text):
        out=[]
        for line in text.splitlines():
            if line.count(',')!=5:continue
            try:out.append([float(x) for x in line.split(',')])
            except ValueError:continue
        return np.array(out)
    reference=rows(expected);actual=rows(observed)
    assert reference.shape==actual.shape==(606,6)
    np.testing.assert_array_equal(actual,reference)


@pytest.mark.parametrize('rho',[1.,1.1])
def test_author_action_matches_independent_quadrature_of_all_three_segments(rho):
    V1=2100.;B=1168.;C=70.;energies=np.array([1.,100.,500.,1500.])
    record=evaluate(barrier_cm=V1,frequency_cm=B,C_cm=C,reverse_barrier_cm=V1*rho*rho,
        energies_above_reactant_cm=energies)
    p=record['parameters'];v1=p['v1'];Db=p['Db']
    def potential(y):
        y=np.asarray(y);alpha=np.where(y<p['ybr'],p['alfr'],np.where(y>p['ybp'],p['alfp'],p['alfb']))
        shift=np.where(y<p['ybr'],p['dr'],np.where(y>p['ybp'],p['dp'],0.))
        t=expit(alpha*(y-shift));shape=(1-rho*rho)*t+(1+rho)**2*t*(1-t)
        return np.where((y>=p['ybr'])&(y<=p['ybp']),v1-Db+Db*shape,v1*shape)
    # Convert the author's own internally consistent action units to the
    # production K used by the independent integrator; do not change its code.
    K_author=2*Db/(p['headb']*p['alfb'])**2
    coordinate_scale=np.sqrt(kinetic_scale_cm()/K_author)
    top=-np.log(rho)/p['alfb'];extent=40/min(p['alfr'],p['alfb'],p['alfp'])
    observed=[]
    for E in energies*AUTHOR_KCAL_PER_CM:
        l=brentq(lambda y:potential(y)-E,top-extent,top)
        r=brentq(lambda y:potential(y)-E,top,top+extent)
        observed.append(finite_action(lambda x:potential(x/coordinate_scale),E,
            l*coordinate_scale,r*coordinate_scale,np.array([p['ybr'],p['ybp']])*coordinate_scale,order=64))
    np.testing.assert_allclose(observed,record['theta'],atol=2e-7)
    assert np.all(np.array(record['threshold_probability'])<=record['probability'])


def test_adapter_rejects_missing_positive_physical_barriers():
    with pytest.raises(ValueError,match='positive'):evaluate(barrier_cm=-1.,frequency_cm=1000.,C_cm=50.,reverse_barrier_cm=10.,energies_above_reactant_cm=[1.])


def test_reference_rejects_corrupt_archive_before_creating_source(tmp_path,monkeypatch):
    import wagner2013_reference as adapter
    archive=tmp_path/'bad.zip';archive.write_bytes(b'not the published reference')
    source=tmp_path/'code/paprob1.f'
    monkeypatch.setattr(adapter,'REFERENCE_ARCHIVE',archive)
    monkeypatch.setattr(adapter,'SOURCE',source)
    with pytest.raises(ValueError,match='archive fingerprint'):
        adapter.reference_source()
    assert not source.exists()


def test_reference_rejects_modified_cache_without_overwriting_it(tmp_path,monkeypatch):
    import wagner2013_reference as adapter
    source=tmp_path/'paprob1.f';source.write_bytes(b'modified source')
    monkeypatch.setattr(adapter,'SOURCE',source)
    with pytest.raises(ValueError,match='cached Wagner Fortran fingerprint'):
        adapter.reference_source()
    assert source.read_bytes()==b'modified source'
