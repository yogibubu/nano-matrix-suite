"""Resource-only adapter for immutable indole electronic drivers.

The native Coulomb contraction consumes shared, full-precision exact integrals.
No installed PySCF files, functional coefficients or solver tolerances change.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import runpy
import sys


def configure(settings):
    global _configured
    if globals().get("_configured") == settings:
        return
    if globals().get("_configured") is not None:
        raise RuntimeError("Conflicting resource adapters in one process")
    _configured = settings.copy()
    from pyscf import lib, scf
    from threadpoolctl import threadpool_limits
    from indole_eri_cache import attach, require_compute_host

    require_compute_host()
    # Keep both controllers alive throughout the electronic driver.
    global _controllers
    _controllers = [
        threadpool_limits(limits=1, user_api="blas"),
        threadpool_limits(limits=settings["threads"], user_api="openmp"),
    ]
    native_threads = lib.num_threads

    def capped_threads(n=None):
        return native_threads() if n is None else native_threads(min(n, settings["threads"]))

    lib.num_threads = capped_threads
    lib.num_threads(settings["threads"])
    original_jk = scf.hf.RHF.get_jk

    def cached_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None):
        target = self.mol if mol is None else mol
        self.max_memory = settings["memory_mb"]
        target.max_memory = settings["memory_mb"]
        if target is self.mol and not omega and not target.omega and target.nao <= 500:
            attach(self, Path(settings["eri_cache"]))
        return original_jk(self, mol, dm, hermi, with_j, with_k, omega)

    scf.hf.RHF.get_jk = cached_jk
    from indole_mc_integral_reuse import install

    install()
    driver = Path(settings["driver"]).resolve()
    sys.path.insert(0, str(driver.parent))
    helper = importlib.import_module("indole_mc_surfaces")
    original_load = helper.load_reference

    def load_reference(*args, **kwargs):
        model = original_load(*args, **kwargs)
        model.max_memory = model.mol.max_memory = model._scf.max_memory = settings["memory_mb"]
        attach(model._scf, Path(settings["eri_cache"]))
        return model

    helper.load_reference = load_reference


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--eri-cache", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--memory-mb", type=int, default=128000)
    p.add_argument("--record", type=Path, required=True)
    a, remaining = p.parse_known_args()
    if remaining and remaining[0] == "--":
        remaining = remaining[1:]
    if a.threads < 1 or a.memory_mb < 64000:
        raise ValueError("Invalid resource budget")
    os.environ.update(
        OMP_NUM_THREADS=str(a.threads),
        OMP_THREAD_LIMIT=str(a.threads),
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_WAIT_POLICY="PASSIVE",
        OMP_MAX_ACTIVE_LEVELS="1",
        KMP_BLOCKTIME="0",
        INDOLE_TDA_CACHE=str(a.eri_cache.parent / "shared_h20_tda"),
    )
    settings = dict(
        threads=a.threads,
        memory_mb=a.memory_mb,
        eri_cache=str(a.eri_cache),
        driver=str(a.driver.resolve()),
    )
    os.environ["INDOLE_EXACT_RESOURCES"] = json.dumps(settings)
    configure(settings)
    from pyscf import lib
    from threadpoolctl import threadpool_info

    driver = a.driver.resolve()
    a.record.parent.mkdir(parents=True, exist_ok=True)
    a.record.write_text(
        json.dumps(
            dict(
                driver=str(driver),
                arguments=remaining,
                host=__import__("platform").node(),
                memory_MB=a.memory_mb,
                OpenMP_threads=lib.num_threads(),
                BLAS_threads=1,
                BLAS_libraries=threadpool_info(),
                BLAS_preload=os.environ.get("INDOLE_BLAS_PRELOAD"),
                integral_cache=str(a.eri_cache),
                integral_precision="float64",
                integral_operator="Exact native int2e; no density fitting",
                scientific_model_and_tolerances_unchanged=True,
            ),
            indent=2,
        )
        + "\n"
    )
    sys.argv = [str(driver)] + remaining
    runpy.run_path(str(driver), run_name="__main__")


if __name__ == "__mp_main__" and os.environ.get("INDOLE_EXACT_RESOURCES"):
    configure(json.loads(os.environ["INDOLE_EXACT_RESOURCES"]))


if __name__ == "__main__":
    main()
