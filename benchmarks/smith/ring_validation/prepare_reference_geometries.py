#!/usr/bin/env python3
"""Generate and GFN2-xTB-optimize the frozen molecular validation set."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_chem import read_geometry, write_xyz  # noqa: E402
from matrix_link.smiles import smiles_to_geometry  # noqa: E402
from matrix_switch import STRICT_SWITCH  # noqa: E402


HERE = Path(__file__).resolve().parent
FIXTURES = ROOT / "tests" / "fixtures" / "test_molecules" / "molecules"
SYSTEMS = {
    "cyclopentane": {"kind": "smiles", "source": "C1CCCC1", "class": "monocycle"},
    "tetrahydrofuran": {"kind": "smiles", "source": "C1CCOC1", "class": "heterocycle"},
    "cyclohexane": {"kind": "smiles", "source": "C1CCCCC1", "class": "monocycle"},
    "oxane": {"kind": "smiles", "source": "C1CCOCC1", "class": "heterocycle"},
    "cycloheptane": {"kind": "smiles", "source": "C1CCCCCC1", "class": "monocycle"},
    "cyclooctane": {"kind": "smiles", "source": "C1CCCCCCC1", "class": "monocycle"},
    "cyclononane": {"kind": "smiles", "source": "C1CCCCCCCC1", "class": "macrocycle"},
    "cyclodecane": {"kind": "smiles", "source": "C1CCCCCCCCC1", "class": "macrocycle"},
    "cyclododecane": {"kind": "smiles", "source": "C1CCCCCCCCCCC1", "class": "macrocycle"},
    "cyclohexadecane": {"kind": "smiles", "source": "C1CCCCCCCCCCCCCCC1", "class": "macrocycle"},
    "azulene": {"kind": "fixture", "source": "azulene.inp", "class": "fused"},
    "decalin": {"kind": "smiles", "source": "C1CCC2CCCCC2C1", "class": "fused"},
    "spiro_4_5_decane": {"kind": "smiles", "source": "C1CCC2(C1)CCCCC2", "class": "spiro"},
    "norbornane": {"kind": "smiles", "source": "C1CC2CCC1C2", "class": "bridged"},
    "cubane": {"kind": "smiles", "source": "C12C3C4C1C5C2C3C45", "class": "cage"},
}


def _initial_geometry(name: str, spec: dict[str, str]):
    if spec["kind"] == "fixture":
        return read_geometry(FIXTURES / spec["source"])
    return smiles_to_geometry(
        spec["source"],
        title=name,
        random_seed=20260722,
        fallback_policy=STRICT_SWITCH,
    )


def main() -> int:
    executable = shutil.which("xtb")
    if executable is None:
        raise RuntimeError("xtb executable not found")
    output = HERE / "results" / "references"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for name, spec in SYSTEMS.items():
        geometry = _initial_geometry(name, spec)
        run_dir = output / "runs" / name
        run_dir.mkdir(parents=True, exist_ok=True)
        source = run_dir / "input.xyz"
        write_xyz(
            source,
            geometry.atoms,
            geometry.coordinates_angstrom,
            comment=(
                f"{name}; source={spec['kind']}:{spec['source']}; "
                "MATRIX SWITCH strict seed where applicable"
            ),
        )
        completed = subprocess.run(
            [executable, "input.xyz", "--gfn", "2", "--opt", "normal", "--acc", "1.0"],
            cwd=run_dir,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=600.0,
            check=False,
        )
        (run_dir / "xtb.out").write_text(completed.stdout, encoding="utf-8")
        optimized = run_dir / "xtbopt.xyz"
        converged = completed.returncode == 0 and optimized.exists() and "OPTIMIZATION CONVERGED" in completed.stdout
        if not converged:
            raise RuntimeError(f"GFN2-xTB reference optimization failed for {name}")
        final_geometry = read_geometry(optimized)
        energy_matches = re.findall(r"TOTAL ENERGY\s+([-+0-9.Ee]+) Eh", completed.stdout)
        iteration_match = re.search(
            r"OPTIMIZATION CONVERGED AFTER\s+(\d+) ITERATIONS", completed.stdout
        )
        target = output / f"{name}.xyz"
        write_xyz(
            target,
            final_geometry.atoms,
            final_geometry.coordinates_angstrom,
            comment=(
                f"{name}; GFN2-xTB optimized from MATRIX SWITCH strict seed; "
                f"E={energy_matches[-1] if energy_matches else 'UNKNOWN'} Eh"
            ),
        )
        record = {
            "system": name,
            "topology_class": spec["class"],
            "source_kind": spec["kind"],
            "source": spec["source"],
            "seed_backend": "matrix-switch",
            "switch_backend_policy": "strict-switch",
            "xtb_version": "6.7.1",
            "route": "--gfn 2 --opt normal --acc 1.0",
            "return_code": completed.returncode,
            "converged": converged,
            "iterations": None if iteration_match is None else int(iteration_match.group(1)),
            "energy_hartree": None if not energy_matches else float(energy_matches[-1]),
            "reference_xyz": target.name,
        }
        records.append(record)
        print(
            f"{name}: PASS iterations={record['iterations']} energy={record['energy_hartree']}",
            flush=True,
        )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "matrix.smith.ring_reference_geometries.v2",
                "systems": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
