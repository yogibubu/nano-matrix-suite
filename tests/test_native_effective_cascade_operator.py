"""Native mechanical contractions must retain resonant poles and kinetic terms."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
import benzonitrile  # noqa: F401
from native_effective_operator import NativeEffectiveOperator
from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM


def test_native_full_virtual_paths_with_fermi_resonance_and_kinetic_derivatives():
    rng=np.random.default_rng(8);n=3;w=np.array([900.,1500.,1800.])
    c=rng.normal(size=(n,)*3)*3
    c=sum(c.transpose(p) for p in permutations(range(3)))/6
    q=rng.normal(size=(n,)*4)*.5
    q=sum(q.transpose(p) for p in permutations(range(4)))/24
    g1=rng.normal(size=(n,)*3)*.01;g1=(g1+g1.swapaxes(0,1))/2
    g2=rng.normal(size=(n,)*4)*.01
    g2=(g2+g2.swapaxes(0,1))/2;g2=(g2+g2.swapaxes(2,3))/2
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q/CM_PER_HARTREE,
        np.diag(w/scale),g1/scale,g2/scale,.17,quartic_coverage='semidiagonal')
    modal=_modalize_sonic_field(field)
    direct=GVPT2EffectiveOperator(field,workspace={'modalized':modal})
    native=NativeEffectiveOperator(field,workspace={'modalized':modal})
    states=[(0,0,0),(1,0,0),(0,0,1),(2,0,0),(1,1,1),(3,0,0),(2,1,0)]
    np.testing.assert_allclose([native.diagonal(s) for s in states],[direct.diagonal(s) for s in states],atol=2e-10,rtol=1e-12)
    for a,b in [(states[1],states[2]),(states[3],states[4]),(states[5],states[6])]:
        np.testing.assert_allclose(native.second_order(a,b),direct.second_order(a,b),atol=2e-10,rtol=1e-12)
