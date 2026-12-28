"""Bounded, process-shared exact Coulomb integrals for bare indole jobs.

Only zero-order scalar Coulomb integrals are cached. Gradients and XC kernels
remain native. Cache keys bind exact coordinates and normalized shell data.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import pyscf
from pyscf import gto


class CacheLease:
    def __init__(self, stream, key):
        self.stream, self.key = stream, key

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def __del__(self):
        self.close()


def require_compute_host():
    import subprocess

    host = platform.node()
    valid = platform.system() == "Linux" and host in {"oracle.sns.it", "neo.sns.it"}
    if platform.system() == "Darwin":
        valid = (
            subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip() == "Mac15,14"
        )
    if not valid:
        raise RuntimeError("ERI acquisition is restricted to authorized compute hosts")


def fingerprint(mol):
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            dict(pyscf=pyscf.__version__, cart=bool(mol.cart), operator="int2e_s8"), sort_keys=True
        ).encode()
    )
    digest.update(np.asarray(mol.atom_coords(), dtype="<f8").tobytes())
    for shell in mol._bas:
        atom, angular, nprim, nctr, kappa = (
            int(shell[i])
            for i in [gto.ATOM_OF, gto.ANG_OF, gto.NPRIM_OF, gto.NCTR_OF, gto.KAPPA_OF]
        )
        digest.update(np.asarray([atom, angular, nprim, nctr, kappa], dtype="<i8").tobytes())
        for start, count in [
            (int(shell[gto.PTR_EXP]), nprim),
            (int(shell[gto.PTR_COEFF]), nprim * nctr),
        ]:
            digest.update(np.asarray(mol._env[start : start + count], dtype="<f8").tobytes())
    return digest.hexdigest()


def prune_cache(root, maximum_bytes, keep):
    with (root / "maintenance.lock").open("a+b") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        files = sorted(root.glob("*.npy"), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in files)
        for path in files:
            if total <= maximum_bytes:
                break
            key = path.stem
            if key == keep:
                continue
            with (root / (key + ".lock")).open("a+b") as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.exists():
                    total -= path.stat().st_size
                    path.unlink()


def coulomb_integrals(mol, root, maximum_bytes=160 * 1024**3):
    require_compute_host()
    if mol.nao > 500 or mol.omega:
        raise ValueError("This exact cache is for scalar Coulomb systems with at most 500 AOs")
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    key = fingerprint(mol)
    path = root / (key + ".npy")
    lock = (root / (key + ".lock")).open("a+b")
    fcntl.flock(lock, fcntl.LOCK_SH)
    pair = mol.nao * (mol.nao + 1) // 2
    size = pair * (pair + 1) // 2
    built = False
    seconds = 0.0
    if not path.exists():
        fcntl.flock(lock, fcntl.LOCK_UN)
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            temporary = root / (key + f".{os.getpid()}.building")
            start = time.monotonic()
            array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float64, shape=(size,))
            result = mol.intor("int2e", aosym="s8", out=array)
            if not np.shares_memory(result, array):
                raise RuntimeError("Integral backend did not use the supplied cache buffer")
            array.flush()
            del result, array
            temporary.replace(path)
            seconds = time.monotonic() - start
            built = True
            note = dict(
                key=key,
                AO_count=mol.nao,
                packed_values=size,
                bytes=size * 8,
                build_seconds=seconds,
                host=platform.node(),
                pyscf=pyscf.__version__,
                precision="float64",
                operator="Unmodified libcint int2e, eightfold Coulomb symmetry",
            )
            (root / (key + ".json")).write_text(json.dumps(note, indent=2) + "\n")
        fcntl.flock(lock, fcntl.LOCK_SH)
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.shape != (size,) or array.dtype != np.float64:
        raise RuntimeError("Cache dimensions/precision mismatch")
    os.utime(path, None)
    prune_cache(root, maximum_bytes, key)
    return (
        array,
        CacheLease(lock, key),
        dict(key=key, built=built, build_seconds=seconds, bytes=size * 8),
    )


def attach(mf, root):
    mol = mf.mol
    if mol.nao > 500 or mol.omega:
        return False
    key = fingerprint(mol)
    if getattr(mf, "_indole_eri_key", None) == key and mf._eri is not None:
        return True
    array, lease, note = coulomb_integrals(mol, root)
    mf._eri = array
    mf._indole_eri_lease = lease
    mf._indole_eri_key = key
    mf._keys = mf._keys | {"_indole_eri_lease", "_indole_eri_key"}
    print("EXACT_ERI_CACHE", json.dumps(note), flush=True)
    return True
