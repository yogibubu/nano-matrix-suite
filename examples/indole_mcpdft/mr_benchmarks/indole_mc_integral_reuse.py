"""Reuse an identical native CASSCF integral transformation across adjoints."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import copy

import numpy as np
from pyscf.mcscf import mc1step
from indole_eri_cache import fingerprint


def install():
    if getattr(mc1step.CASSCF.ao2mo, "_indole_exact_reuse", False):
        return
    original = mc1step.CASSCF.ao2mo
    cache = OrderedDict()

    def ao2mo(self, mo_coeff=None):
        mo = self.mo_coeff if mo_coeff is None else mo_coeff
        if (
            self.mol.nao > 500
            or self.mol.omega
            or np.ndim(mo) != 2
            or getattr(self._scf, "with_df", None) is not None
        ):
            return original(self, mo_coeff)
        key = (
            fingerprint(self.mol),
            self.ncore,
            self.ncas,
            hashlib.sha256(np.asarray(mo, dtype="<f8").tobytes()).hexdigest(),
        )
        if key in cache:
            cache.move_to_end(key)
            print("REUSED_NATIVE_CASSCF_AO2MO", key[-1], flush=True)
            result = copy.copy(cache[key])
            for name in ["ppaa", "papa", "j_pc", "k_pc", "vhf_c"]:
                setattr(result, name, getattr(cache[key], name).copy())
            return result
        transformed = original(self, mo_coeff)
        names = ["ppaa", "papa", "j_pc", "k_pc", "vhf_c"]
        if not all(isinstance(getattr(transformed, name), np.ndarray) for name in names):
            return transformed
        # Native on-top gradients modify working ERIs. Keep an immutable
        # blueprint and provide each adjoint with independent writable arrays.
        template = copy.copy(transformed)
        for name in names:
            value = getattr(transformed, name).copy()
            value.setflags(write=False)
            setattr(template, name, value)
        cache[key] = template
        while len(cache) > 2:
            cache.popitem(last=False)
        return transformed

    ao2mo._indole_exact_reuse = True
    mc1step.CASSCF.ao2mo = ao2mo
