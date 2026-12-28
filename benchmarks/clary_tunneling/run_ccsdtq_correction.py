"""Run the finite CCSDT(Q)-minus-CCSD(T)-Lambda barrier correction.

The calculation is checkpointed per molecule/reference/method and is intended
for a verified Mac Studio or Oracle host.  Geometries are supplied as the
Cartesian blocks from the completed revDSD/jun-cc-pVTZ calculations.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
from pathlib import Path


HARTREE_TO_KJ = 2625.4996394799


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def geometry_from_molpro(text: str) -> list[str]:
    match = re.search(r"geometry=\{(.*?)\}", text, re.S | re.I)
    if not match:
        raise ValueError("Cartesian geometry block not found")
    rows = [line.strip() for line in match.group(1).splitlines() if line.strip()]
    if not rows or any(len(row.split()) != 4 for row in rows):
        raise ValueError("Expected element plus three Cartesian coordinates")
    return rows


def energy(text: str, method: str) -> float:
    labels = {
        "CCSDT(Q)": r"(?:CCSDT\(Q\)|CCSDTQ)\s+energy",
        "CCSD(T)_L": r"CCSD\(T\)_L\s+energy",
    }
    matches = re.findall(labels[method] + r"(?:\s*\[[^\]]+\])?\s*[:=]?\s*(-?\d+\.\d+)", text, re.I)
    if not matches:
        raise ValueError(f"No labelled {method} energy found")
    return float(matches[-1])


def input_text(rows: list[str], reference: str, method: str) -> str:
    mult = 1 if reference == "RHF" else 2
    rohf = "rohftype=semicanonical\nrohfcore=standard\n" if reference == "ROHF" else ""
    return (
        f"basis=cc-pVDZ\ncalc={method}\nscftype={reference}\n"
        f"mult={mult}\ncore=frozen\nmem=32GB\ncctol=10\nscftol=10\n"
        "scfmaxit=200\ngauss=spher\nsymm=off\nunit=angs\n"
        f"{rohf}geom=xyz\n{len(rows)}\nFixed revDSD geometry\n"
        + "\n".join(rows) + "\n"
    )


def run(job: Path) -> None:
    computer_name = subprocess.run(["scutil", "--get", "ComputerName"],
                                   text=True, capture_output=True, check=False).stdout.strip()
    if computer_name != "Mac Studio di Vincenzo" and socket.getfqdn() != "oracle.sns.it":
        raise RuntimeError("Run only on the verified Mac Studio or Oracle")
    source = job / "geometry"
    root = job / "ccsdtq_correction"
    root.mkdir(parents=True, exist_ok=True)
    cases = {name: geometry_from_molpro((source / f"{name}.molpro").read_text())
             for name in ("OH", "methanol", "TS")}
    references = {"OH": ("UHF", "ROHF"), "methanol": ("RHF",), "TS": ("UHF", "ROHF")}
    results = {}
    for case, refs in references.items():
        results[case] = {}
        for ref in refs:
            results[case][ref] = {}
            for method in ("CCSD(T)_L", "CCSDT(Q)"):
                folder = root / ref / case / method.replace("(", "_").replace(")", "")
                folder.mkdir(parents=True, exist_ok=True)
                inp = input_text(cases[case], ref, method)
                signature = sha(inp)
                (folder / "MINP").write_text(inp)
                record = folder / "result.json"
                if record.exists():
                    data = json.loads(record.read_text())
                    if data.get("input_sha256") != signature:
                        raise RuntimeError(f"Input identity changed: {folder}")
                else:
                    out = folder / "calculation.out"
                    env = os.environ.copy()
                    env.update({"OMP_NUM_THREADS": "16", "OMP_THREAD_LIMIT": "16",
                                "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
                    mrcc_dir = "/Users/vincenzobarone/mrcc-development-macos-src"
                    env["PATH"] = mrcc_dir + os.pathsep + env.get("PATH", "")
                    proc = subprocess.run([mrcc_dir + "/dmrcc"],
                                          cwd=folder, env=env, text=True,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          timeout=172800, check=False)
                    out.write_text(proc.stdout)
                    if proc.returncode:
                        raise RuntimeError(f"MRCC failed ({proc.returncode}): {folder}")
                    value = energy(proc.stdout, method)
                    data = {"case": case, "reference": ref, "method": method,
                            "energy_hartree": value, "input_sha256": signature}
                    record.write_text(json.dumps(data, indent=2) + "\n")
                results[case][ref][method] = data["energy_hartree"]
                (root / "status.json").write_text(json.dumps({"stage": "running", "results": results}, indent=2) + "\n")
    barriers = {}
    for ref in ("UHF", "ROHF"):
        barriers[ref] = {}
        for method in ("CCSD(T)_L", "CCSDT(Q)"):
            barriers[ref][method] = (results["TS"][ref][method] - results["OH"][ref][method] - results["methanol"]["RHF"][method]) * HARTREE_TO_KJ
        barriers[ref]["correction"] = barriers[ref]["CCSDT(Q)"] - barriers[ref]["CCSD(T)_L"]
    output = {"basis": "cc-pVDZ", "geometry_level": "revDSD-PBEP86-D3(BJ)/jun-cc-pVTZ",
              "results": results, "barriers_kj_mol": barriers,
              "composite_reference": "CCSD(T)_Lambda/jun-cc-pVTZ + [CCSDT(Q)-CCSD(T)_Lambda]/cc-pVDZ"}
    (root / "comparison.json").write_text(json.dumps(output, indent=2) + "\n")
    (root / "status.json").write_text(json.dumps({"stage": "completed", **output}, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(__import__("sys").argv[1]))
