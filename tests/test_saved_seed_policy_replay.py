"""Saved fields retain their declared pair physics on the unified native runtime."""
import hashlib
import sys
import types
from pathlib import Path
import numpy as np
import pytest

REFERENCE_SHA256 = 'de93ff972db5a16441c58e4b2f3dd4dac78c5dad4ea38381f080675706e0ef1e'


@pytest.fixture(scope="module")
def frozen_seed_reference():
    p=Path(__file__).parent/'reference/seed_runtime_19040.py'
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==REFERENCE_SHA256
    name='matrix_zaff._test_frozen_seed_19040'
    module=types.ModuleType(name)
    module.__package__='matrix_zaff'
    sys.modules[name]=module
    try:
        exec(compile(raw,str(p),'exec'),module.__dict__)
        yield module
    finally:
        sys.modules.pop(name,None)


@pytest.mark.parametrize('case',['LaF3','LaCl3','GdF3','GdCl3','LuF3','LuCl3'])
@pytest.mark.parametrize('point',['center','first_control','last_control'])
def test_saved_explicit_pair_policy_matches_frozen_python_reference(case,point,frozen_seed_reference,monkeypatch):
    pytest.importorskip('matrix_zaff._zaff_native')
    from matrix_zaff.lanthanides import _qualified_radial_payload
    from matrix_zaff.seed_runtime import evaluate_zaff_seed_model,evaluate_zaff_seed_energy
    r=_qualified_radial_payload()['cases'][case]
    ref=r['reference'];q=r['qualification']
    i={'center':ref['center_index'],'first_control':q['validation_indices'][0],
       'last_control':q['validation_indices'][-1]}[point]
    xyz=np.asarray(ref['coordinates_angstrom'][i])
    monkeypatch.setenv('MATRIX_NUMERICAL_BACKEND','python')
    before=frozen_seed_reference.evaluate_zaff_seed_model(r['model'],xyz,hessian=True)
    monkeypatch.setenv('MATRIX_NUMERICAL_BACKEND','compiled')
    after=evaluate_zaff_seed_model(r['model'],xyz,hessian=True)
    assert after.energy_hartree==pytest.approx(before.energy_hartree,abs=1e-12,rel=1e-12)
    np.testing.assert_allclose(after.gradient_hartree_per_bohr,before.gradient_hartree_per_bohr,atol=1e-10,rtol=1e-9)
    np.testing.assert_allclose(after.hessian_hartree_per_bohr2,before.hessian_hartree_per_bohr2,atol=1e-9,rtol=1e-8)
    energy,_=evaluate_zaff_seed_energy(r['model'],xyz)
    assert energy==pytest.approx(after.energy_hartree,abs=1e-12,rel=1e-12)
