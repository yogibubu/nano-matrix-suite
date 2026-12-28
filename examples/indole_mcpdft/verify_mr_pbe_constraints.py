"""Verify exact pure-state RDM contractions relevant to MR PBE hybrids.

No electronic optimization or functional fit. Linear-hole mixing results
are conditional on normalized parent DFT exchange/correlation holes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pyscf
from pyscf import fci, lib
from pyscf.mcpdft import _dms


def inspect_state(ci, norb, nelec, label, rng):
    n = sum(nelec)
    dm1, dm2 = fci.direct_spin1.make_rdm12(ci, norb, nelec)
    spin_dm1 = np.asarray(fci.direct_spin1.make_rdm1s(ci, norb, nelec))
    np.testing.assert_allclose(np.trace(dm1), n, rtol=0, atol=1e-8)
    np.testing.assert_allclose(dm1, spin_dm1.sum(axis=0), rtol=0, atol=1e-10)
    expected_contraction = sum(d@d for d in spin_dm1)-dm1
    cumulant = _dms.dm2_cumulant(dm2, spin_dm1)
    contraction = np.einsum('pqrr->pq', cumulant)
    np.testing.assert_allclose(np.einsum('pqrr->pq', dm2), (n-1)*dm1, rtol=0, atol=1e-8)
    np.testing.assert_allclose(contraction, expected_contraction, rtol=0, atol=1e-8)
    defect = float(n-sum(np.trace(d@d) for d in spin_dm1))
    np.testing.assert_allclose(np.trace(contraction), -defect, rtol=0, atol=1e-8)
    rotation, _ = np.linalg.qr(rng.normal(size=(norb, norb)))
    rotated_dm1s = np.array([rotation.T@d@rotation for d in spin_dm1])
    rotated_cumulant = np.einsum('ap,bq,cr,ds,abcd->pqrs', rotation, rotation, rotation, rotation,
                                  cumulant, optimize=True)
    rotated_expected = sum(d@d for d in rotated_dm1s)-rotated_dm1s.sum(axis=0)
    np.testing.assert_allclose(np.einsum('pqrr->pq', rotated_cumulant), rotated_expected, rtol=0, atol=1e-8)
    rotated_defect = float(n-sum(np.trace(d@d) for d in rotated_dm1s))
    np.testing.assert_allclose(defect, rotated_defect, rtol=0, atol=1e-8)
    residuals = {}
    for beta in [0., .25, .5]:
        alpha = .25
        # Number moment of the explicitly stated linear-hole ansatz.
        mixed_pair_number = n*n-alpha*sum(np.trace(d@d) for d in spin_dm1)+beta*np.trace(contraction)-(1-alpha)*n
        residual = float(mixed_pair_number-n*(n-1))
        np.testing.assert_allclose(residual, (alpha-beta)*defect, rtol=0, atol=1e-8)
        residuals[str(beta)] = residual
    return dict(label=label, orbitals=norb, electrons=n, idempotency_defect=defect,
                max_contraction_error=float(np.max(abs(contraction-expected_contraction))),
                orbital_rotation_defect_error=abs(defect-rotated_defect),
                conditional_linear_hole_number_residuals=residuals,
                natural_spin_occupations=[np.linalg.eigvalsh(d).tolist() for d in spin_dm1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    assert platform.system() == 'Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'], text=True).strip() == 'Mac15,14'
    lib.num_threads(2)
    rng = np.random.default_rng(20261223)
    hf = np.zeros((2,2)); hf[0,0] = 1.
    two_config = np.diag(np.sqrt([.7,.3]))
    states = [inspect_state(hf,2,(1,1),'synthetic single determinant',rng),
              inspect_state(two_config,2,(1,1),'synthetic two-configuration singlet',rng)]
    np.testing.assert_allclose(states[0]['idempotency_defect'], 0., rtol=0, atol=1e-10)
    np.testing.assert_allclose(states[1]['idempotency_defect'], .84, rtol=0, atol=1e-10)
    sources = []
    for profile, norb, names in [('mayccpvtz',9,['S0','Lb','La']),
                                 ('junccpvtz',9,['S0','Lb','La']),
                                 ('may_pi_extra',11,['S0','Lb-like','other; not La'])]:
        path = a.root/'mc25_basis_active'/profile/'wavefunction.npz'
        data = np.load(path)
        sources.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for ci,name in zip(data['ci'],names):
            states.append(inspect_state(ci,norb,(5,5),profile+' '+name,rng))
    result = dict(host=platform.node(), pyscf_version=pyscf.__version__, sources=sources,
                  driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), states=states,
                  checks='fixed-N contraction; cumulant identity; determinant limit; analytic correlated singlet; random orbital covariance',
                  interpretation='D diagnoses non-idempotency of each pure reference state. It is not the fraction of total or missing correlation, is not guaranteed monotonic with active-space growth, and does not determine beta.',
                  hole_statement='Only the explicitly stated linear-hole construction has residual (alpha-beta)D. This does not forbid other normalized-hole representations or prove that unequal-coefficient energy functionals cannot exist.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps({x['label']:x['idempotency_defect'] for x in states},indent=2),flush=True)


if __name__ == '__main__':
    main()
