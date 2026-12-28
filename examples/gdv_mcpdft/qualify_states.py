"""Validate native individual-state densities, integrals and MC energies."""

import argparse
import json
from pathlib import Path
import re
import socket
from scipy.io import FortranFile, FortranEOFError
import numpy as np
from pyscf import ao2mo, dft, fci, gto, lib, mcscf, mcpdft, scf
from pyscf.fci import cistring


def fchk_field(path, name):
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if line[:43].strip() == name:
            if "N=" not in line:
                return float(line.split()[-1])
            size = int(line.split("N=")[1])
            values = []
            for row in lines[i + 1 :]:
                values.extend(row.replace("D", "E").split())
                if len(values) >= size:
                    return np.asarray(values[:size], dtype=float)
    raise KeyError(name)


def state_file(path):
    with path.open() as stream:
        n, nc, m, ns, i, ne, nd = map(int, stream.readline().split())
        energy, d, k, w, s2 = map(float, stream.readline().replace("D", "E").split())
        arrays = []
        for size in [
            n * n,
            m * m,
            m**4,
            (m * (m + 1) // 2) * (m * (m + 1) // 2 + 1) // 2,
            nd * nd,
            nd,
        ]:
            data = []
            while len(data) < size:
                line = stream.readline()
                if not line:
                    raise ValueError(f"Truncated native state file: {path}")
                data.extend(line.replace("D", "E").split())
            arrays.append(np.array(data, dtype=float))
    return dict(
        n=n,
        ncore=nc,
        ncas=m,
        nstates=ns,
        state=i,
        ne=ne,
        nstr=nd,
        energy=energy,
        index=d,
        kos=k,
        weight=w,
        s2=s2,
        mo=arrays[0].reshape((n, n), order="F").T,
        da=arrays[1].reshape((m, m), order="F"),
        ab=arrays[2].reshape((m,) * 4, order="F"),
        eri=ao2mo.restore(1, arrays[3], m),
        ci=arrays[4].reshape((nd, nd), order="F"),
        strings=arrays[5].astype(int),
    )


class NativeGrid(dft.gen_grid.Grids):
    """Retain the native quadrature across PySCF's same-molecule reset.

    This is confined to the comparison. A geometry or basis change fails;
    it cannot silently reuse the grid for a different electronic problem.
    """

    def reset(self, mol=None):
        if mol is not None:
            if mol._basis != self.mol._basis or not np.array_equal(
                mol.atom_coords(), self.mol.atom_coords()
            ):
                raise ValueError("Native qualification grid belongs to another molecule.")
            self.mol = mol
        return self


def read_grid(path):
    chunks = []
    with FortranFile(path, "r") as stream:
        while True:
            try:
                n = int(stream.read_ints(np.int64)[0])
            except FortranEOFError:
                break
            row = stream.read_reals(np.float64).reshape((15, n)).T
            chunks.append(row)
    if not chunks:
        raise ValueError("Empty native quadrature export")
    return np.concatenate(chunks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("owner", type=Path)
    a = p.parse_args()
    if socket.gethostname() != "oracle.sns.it":
        raise RuntimeError("Run electronic qualification on Oracle.")
    import sys

    sys.path.insert(0, str(a.owner))
    from mc_pbe_gradients import energy_and_gradient

    lib.num_threads(2)
    numbers = fchk_field(a.folder / "water.fchk", "Atomic numbers").astype(int)
    xyz = fchk_field(a.folder / "water.fchk", "Current cartesian coordinates").reshape((-1, 3))
    mol = gto.M(atom=list(zip(numbers, xyz)), unit="Bohr", basis="sto-3g", spin=0, verbose=0)
    mf = scf.RHF(mol)
    records = [state_file(x) for x in sorted(a.folder.glob("matrix_mc_state_*.dat"))]
    result = []
    cis = []
    overlap = mol.intor("int1e_ovlp")
    common = sum(r["weight"] * r["index"] for r in records)
    for r in records:
        m, ne = r["ncas"], r["ne"]
        mo = r["mo"]
        canonical = cistring.make_strings(range(m), ne)
        reorder = [list(r["strings"]).index(x) for x in canonical]
        ci = r["ci"][np.ix_(reorder, reorder)]
        cis.append(ci)
        (da, db), (_, ab, _) = fci.direct_spin1.make_rdm12s(ci, m, (ne, ne))
        dm_error = float(np.max(abs(da - r["da"])))
        ab_error = float(np.max(abs(ab - r["ab"])))
        active = mo[:, r["ncore"] : r["ncore"] + m]
        eri = ao2mo.restore(1, ao2mo.kernel(mol, active), m)
        int_error = float(np.max(abs(eri - r["eri"])))
        kos = float(np.einsum("pqrs,pqrs->", eri, ab - np.einsum("pq,rs->pqrs", da, db)))
        ortho = float(np.max(abs(mo.T @ overlap @ mo - np.eye(mo.shape[1]))))
        cas = mcscf.CASSCF(mf, m, (ne, ne))
        cas.mo_coeff = mo
        cas.ci = ci
        h1, ecore = cas.get_h1eff()
        e = float(fci.direct_spin1.energy(h1, eri, ci, m, (ne, ne)) + ecore)
        result.append(
            dict(
                state=r["state"],
                rdm1_error=dm_error,
                rdm2_ab_error=ab_error,
                eri_error=int_error,
                kos_native=r["kos"],
                kos_pyscf=kos,
                mo_orthogonality_error=ortho,
                energy_native=r["energy"],
                energy_replay=e,
            )
        )
    model = mcpdft.CASSCF(mf, "tPBE", records[0]["ncas"], (records[0]["ne"],) * 2)
    model = model.state_average_([r["weight"] for r in records])
    model.mo_coeff = records[0]["mo"].copy()
    model.ci = cis
    model.e_mcscf = np.array([r["energy"] for r in records])
    model.e_cas = model.e_mcscf - model.get_h1eff()[1]
    model.fcisolver.e_states = model.e_mcscf.copy()
    model.converged = True
    native_text = (a.folder / "native.log").read_text()
    if "Normal termination" not in native_text:
        raise RuntimeError("Native calculation did not finish normally.")
    energy_rows = re.findall(
        r"MATRIX MC energies state=\s*(\d+)\s+tPBE/tPBE0/ours=([^\n]+)", native_text
    )
    components = re.findall(r"MATRIX MC classical/X/Css/Cos/Kos=([^\n]+)", native_text)
    if len(energy_rows) != len(records) or len(components) != len(records):
        raise ValueError("Incomplete native functional output.")
    for i, r in enumerate(records):
        grid = read_grid(a.folder / f"matrix_mc_grid_{i + 1:03d}.bin")
        model.otfnal.grids = NativeGrid(mol)
        model.otfnal.grids.coords = np.ascontiguousarray(grid[:, :3])
        model.otfnal.grids.weights = np.ascontiguousarray(grid[:, 3])
        model.otfnal.grids.non0tab = None
        model.otfnal.grids.screen_index = None
        tpbe = float(model.energy_tot(state=i)[0])
        ours = energy_and_gradient(model, i, with_gradient=False)[0]
        native = np.array(list(map(float, energy_rows[i][1].split())))
        expected = np.array([tpbe, 0.25 * r["energy"] + 0.75 * tpbe, ours])
        result[i]["native_energies"] = native.tolist()
        result[i]["pyscf_energies_on_native_grid"] = expected.tolist()
        result[i]["energy_errors_hartree"] = (native - expected).tolist()
        result[i]["grid_points"] = len(grid)
        point_errors = np.zeros(3)
        libxc_integrals = np.zeros(3)
        for start in range(0, len(grid), 8192):
            g = grid[start : start + 8192]
            rho = np.array(
                [np.column_stack([g[:, 4], g[:, 6:9]]).T, np.column_stack([g[:, 5], g[:, 9:12]]).T]
            )
            den = rho[:, 0].sum(axis=0)
            x = den * dft.libxc.eval_xc("GGA_X_PBE", rho, spin=1, deriv=0)[0]
            c = den * dft.libxc.eval_xc("GGA_C_PBE", rho, spin=1, deriv=0)[0]
            zero = np.zeros_like(rho[0])
            cs = rho[0, 0] * dft.libxc.eval_xc("GGA_C_PBE", (rho[0], zero), spin=1, deriv=0)[0]
            cs += rho[1, 0] * dft.libxc.eval_xc("GGA_C_PBE", (zero, rho[1]), spin=1, deriv=0)[0]
            values = np.column_stack([x, c, cs])
            point_errors = np.maximum(point_errors, np.max(abs(values - g[:, 12:15]), axis=0))
            libxc_integrals += g[:, 3] @ values
        result[i]["native_PBE_vs_LibXC_pointwise_errors"] = point_errors.tolist()
        result[i]["LibXC_integrals_X_C_Css"] = libxc_integrals.tolist()
    failures = []
    for r in result:
        for key in ["rdm1_error", "rdm2_ab_error"]:
            if r[key] > 1e-12:
                failures.append((r["state"], key))
        if r["eri_error"] > 1e-6:
            failures.append((r["state"], "integrals"))
        if abs(r["energy_replay"] - r["energy_native"]) > 1e-6:
            failures.append((r["state"], "CAS replay"))
        if max(abs(x) for x in r["energy_errors_hartree"]) > 1e-7:
            failures.append((r["state"], "MC energy"))
    report = dict(
        host=socket.gethostname(),
        common_descriptor=common,
        states=result,
        status="PASS" if not failures else "FAIL",
        failures=failures,
    )

    (a.folder / "rdm_qualification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if failures:
        raise RuntimeError("Native MC energy qualification failed.")


if __name__ == "__main__":
    main()
