"""Independent nonzero-core regression for native CASSCF integral reuse."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, lib
from indole_eri_cache import attach, require_compute_host
from verify_mc_pbe_gradients import make_reference
from mc_pbe_gradients import energy_and_gradient


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    require_compute_host()
    lib.num_threads(2)
    a.output.mkdir(exist_ok=True, parents=True)
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="cc-pvdz", verbose=0)
    model = make_reference(mol, a.output / "reference")
    assert model.ncore == 1
    before = [energy_and_gradient(model, state) for state in [0, 1]]
    from indole_mc_integral_reuse import install

    install()
    attach(model._scf, a.output / "eri")
    model.max_memory = model.mol.max_memory = model._scf.max_memory = 128000
    after = [energy_and_gradient(model, state) for state in [0, 1]]
    energy_error = max(abs(x[0] - y[0]) for x, y in zip(before, after))
    gradient_error = max(float(np.max(abs(x[1] - y[1]))) for x, y in zip(before, after))
    assert energy_error < 1e-9 and gradient_error < 1e-8
    record = dict(
        status="PASS",
        core_orbitals=model.ncore,
        CAS=[2, 2],
        states=[0, 1],
        energy_error_hartree=energy_error,
        gradient_error_hartree_per_bohr=gradient_error,
        scope="Nonzero-core implementation regression; not an indole result",
    )
    (a.output / "qualification.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
