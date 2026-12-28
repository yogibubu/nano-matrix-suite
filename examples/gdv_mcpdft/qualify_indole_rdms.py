"""Replay archived indole CI vectors through the native Fortran density code.

No electronic calculation, orbital change or checkpoint update is performed.
"""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
import numpy as np
from pyscf import fci, lib
from pyscf.fci import cistring


def main():
    p = argparse.ArgumentParser()
    p.add_argument("exe", type=Path)
    p.add_argument("wavefunction", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if socket.gethostname() != "oracle.sns.it":
        raise RuntimeError("Run the density replay on Oracle.")
    lib.num_threads(2)
    with np.load(a.wavefunction) as archive:
        roots = archive["ci"].copy()
    m, ne = 9, 5
    n = roots.shape[1]
    native_strings = np.array(
        list(
            map(
                int,
                subprocess.check_output(
                    [str(a.exe.resolve())], input=f"{m} {ne} {n} 0\n", text=True
                ).split(),
            )
        )
    )
    canonical = list(cistring.make_strings(range(m), ne))
    reorder = [canonical.index(x) for x in native_strings]
    rows = []
    for i, ci in enumerate(roots):
        np.testing.assert_allclose(ci, ci.T, rtol=0, atol=1e-10)
        n = ci.shape[0]
        # GDV's lexical string order is read explicitly; it is not the
        # canonical integer ordering used by PySCF for larger spaces.
        native_ci = ci[np.ix_(reorder, reorder)]
        packed = np.array(
            [
                native_ci[j, k] * (np.sqrt(2.0) if j != k else 1.0)
                for j in range(n)
                for k in range(j + 1)
            ]
        )
        text = f"{m} {ne} {n} {len(packed)}\n"
        text += "\n".join(f"{v:.17e}" for v in packed) + "\n"
        start = time.perf_counter()
        out = subprocess.check_output([str(a.exe.resolve())], input=text, text=True)
        elapsed = time.perf_counter() - start
        values = np.array(list(map(float, out.replace("D", "E").split())))
        d, s2 = values[:2]
        dm = values[2 : 2 + m * m].reshape((m, m), order="F")
        ab = values[2 + m * m :].reshape((m,) * 4, order="F")
        (da, db), (_, ref, _) = fci.direct_spin1.make_rdm12s(ci, m, (ne, ne))
        target = 0.5 * sum(np.trace(x - x @ x) for x in (da, db))
        rows.append(
            dict(
                state=i,
                rdm1_error=float(np.max(abs(dm - da))),
                rdm2_ab_error=float(np.max(abs(ab - ref))),
                descriptor=float(d),
                descriptor_error=float(abs(d - target)),
                spin_squared=float(s2),
                seconds=elapsed,
            )
        )
    passed = all(
        max(x["rdm1_error"], x["rdm2_ab_error"], x["descriptor_error"], abs(x["spin_squared"]))
        < 1e-11
        for x in rows
    )
    result = dict(
        host=socket.gethostname(),
        source=str(a.wavefunction),
        active_space="CAS(10,9)",
        new_QM_calculations=0,
        states=rows,
        status="PASS" if passed else "FAIL",
    )
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not passed:
        raise RuntimeError("Indole state-density replay failed.")


if __name__ == "__main__":
    main()
