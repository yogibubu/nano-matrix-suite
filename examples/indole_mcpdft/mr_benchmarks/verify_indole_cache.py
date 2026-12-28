"""Remote independent controls of exact integral and TDA reuse."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import dft, gto, lib, scf
from indole_eri_cache import attach, coulomb_integrals, fingerprint, require_compute_host
from indole_tda_cache import canonicalize_scf, solve
from verify_mc_pbe_gradients import make_reference
from mc_pbe_gradients import energy_and_gradient


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    require_compute_host()
    lib.num_threads(2)
    a.output.mkdir(exist_ok=True, parents=True)
    mol = gto.M(atom="H 0 0 0; H 0 0 .76", basis="cc-pvdz", verbose=0)
    integral, lease, _ = coulomb_integrals(mol, a.output / "eri")
    assert np.array_equal(integral, mol.intor("int2e", aosym="s8"))
    other, lease2, note = coulomb_integrals(mol, a.output / "eri")
    assert not note["built"] and np.array_equal(integral, other)
    assert not integral.flags.writeable
    shifted = mol.set_geom_(
        mol.atom_coords() + np.array([[0, 0, 0], [0, 0, 0.001]]), unit="Bohr", inplace=False
    )
    assert fingerprint(mol) != fingerprint(shifted)
    mf = scf.RHF(mol)
    rng = np.random.default_rng(42)
    errors = []
    attach(mf, a.output / "eri")
    for hermi in [0, 1]:
        dm = rng.normal(size=(mol.nao, mol.nao))
        if hermi:
            dm += dm.T
        for with_j, with_k in [(True, True), (True, False), (False, True)]:
            expected = scf.hf.SCF.get_jk(mf, dm=dm, hermi=hermi, with_j=with_j, with_k=with_k)
            actual = mf.get_jk(dm=dm, hermi=hermi, with_j=with_j, with_k=with_k)
            errors.extend(
                float(np.max(abs(x - y))) for x, y in zip(expected, actual) if x is not None
            )
    assert max(errors) < 1e-10
    rks = dft.RKS(mol)
    rks.xc = "0.2*HF+0.8*GGA_X_PBE,GGA_C_PBE"
    rks.grids.level = 4
    rks.conv_tol = 1e-11
    rks.kernel()
    assert rks.converged
    canonicalize_scf(rks, a.output / "tda")
    canonical_mo = rks.mo_coeff.copy()
    rks.mo_coeff[:, 0] *= -1
    canonicalize_scf(rks, a.output / "tda")
    assert np.array_equal(rks.mo_coeff, canonical_mo)
    td = rks.TDA()
    td.nstates = 2
    td.conv_tol = 1e-8
    td.kernel()
    assert all(td.converged)
    baseline = td.nuc_grad_method().kernel(state=1)
    energies = td.e.copy()
    attach(rks, a.output / "eri")
    solve(td, a.output / "tda")
    repeated = rks.TDA()
    repeated.nstates = 2
    repeated.conv_tol = 1e-8
    solve(repeated, a.output / "tda")
    error_tda = float(np.max(abs(repeated.e - energies)))
    error_gradient = float(np.max(abs(repeated.nuc_grad_method().kernel(state=1) - baseline)))
    assert error_tda < 1e-9 and error_gradient < 1e-8
    # A cached success flag cannot override an independently wrong eigenpair.
    solution = next((a.output / "tda").glob("*/tda.npz"))
    original_solution = solution.read_bytes()
    with np.load(solution, allow_pickle=False) as data:
        corrupt = {key: data[key].copy() for key in data.files}
    corrupt["energies"] += 0.001
    np.savez(solution, **corrupt)
    rejected = False
    try:
        solve(repeated, a.output / "tda")
    except RuntimeError:
        rejected = True
    finally:
        solution.write_bytes(original_solution)
    assert rejected
    model = make_reference(mol, a.output / "MC")
    # Force the native direct branch for the independent baseline.
    model._scf._eri = None
    model.mol.max_memory = model._scf.max_memory = model.max_memory = 0
    before = energy_and_gradient(model, 0)
    model.mol.max_memory = model._scf.max_memory = model.max_memory = 128000
    attach(model._scf, a.output / "eri")
    from indole_mc_integral_reuse import install

    install()
    transformed = model.ao2mo()
    snapshots = {
        name: np.asarray(getattr(transformed, name)).copy()
        for name in ["ppaa", "papa", "j_pc", "k_pc", "vhf_c"]
    }
    after = energy_and_gradient(model, 0)
    assert model.ao2mo() is not transformed
    for name, value in snapshots.items():
        assert np.array_equal(np.asarray(getattr(transformed, name)), value)
    mc_energy = abs(after[0] - before[0])
    mc_gradient = float(np.max(abs(after[1] - before[1])))
    assert mc_energy < 1e-9 and mc_gradient < 1e-8
    result = dict(
        status="PASS",
        max_JK_error=max(errors),
        TDA_energy_error=error_tda,
        TDA_gradient_error=error_gradient,
        MC_energy_error=mc_energy,
        MC_gradient_error=mc_gradient,
        exact_integral_array_equal=True,
        immutable_shared_array=True,
        geometry_invalidation=True,
        corrupt_TDA_eigenpair_rejected=True,
        common_SCF_gauge_restored=True,
        CASSCF_transformation_reused_and_unchanged=True,
        scope="Implementation controls, not molecular spectrum qualification",
    )
    (a.output / "qualification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    lease.close()
    lease2.close()


if __name__ == "__main__":
    main()
