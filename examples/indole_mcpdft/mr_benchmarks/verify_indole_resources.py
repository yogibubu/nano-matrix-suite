"""Check resource limits and exact cache inheritance in spawned workers."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path


def worker():
    from qualify_indole_mc_gradients import _execution_resources

    _execution_resources()
    import numpy as np
    from pyscf import gto, lib, scf

    lib.num_threads(999)
    mol = gto.M(atom="H 0 0 0; H 0 0 1", basis="sto-3g", verbose=0)
    mf = scf.RHF(mol)
    mf.get_jk(dm=np.eye(mol.nao))
    return dict(
        threads=lib.num_threads(),
        memory_MB=mf.max_memory,
        shared_exact_ERI=isinstance(mf._eri, np.memmap),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    from indole_eri_cache import require_compute_host

    require_compute_host()
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        result = pool.submit(worker).result()
    assert result == dict(threads=2, memory_MB=128000, shared_exact_ERI=True)
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(dict(status="PASS", spawned_worker=result), indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
