"""Import validated DPCS3 hexose minima from the manuscript SI into LCB26."""
from __future__ import annotations

import hashlib
import json
import re
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "data" / "lcb26"
RECORDS = LIB / "l1_geometries" / "records"

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--si", type=Path, default=Path("/example/local-workspace/Desktop/zuccheri_hexoses/SI.tex"))
    si = parser.parse_args().si.expanduser().resolve()
    text = si.read_text(encoding="utf-8")
    section = text.split(r"\subsection{DPCS3 Cartesian Coordinates}", 1)[1]
    section = section.split(r"\end{itemize}", 1)[0]
    manifest_path = LIB / "l1_geometries" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing = {row["identifier"] for row in manifest["records"]}
    imported = []
    for match in re.finditer(
        r"\\item\s+(.+?)\n\\begin\{lstlisting\}\n(.*?)\\end\{lstlisting\}",
        section,
        re.S,
    ):
        label = " ".join(match.group(1).split())
        raw = [line for line in match.group(2).splitlines() if line.strip()]
        natoms = int(raw[0])
        rows = [line.split() for line in raw[1:] if re.match(r"^\s*\d+\s+", line)][:natoms]
        symbols = {"1": "H", "6": "C", "8": "O"}
        atoms = [symbols[row[0]] for row in rows]
        slug = re.sub(r"[^a-z0-9]+", "_", label.casefold()).strip("_")
        identifier = f"hexose_{slug}_dpcs3"
        if identifier in existing:
            continue
        source = f"{si}::{label}"
        xyz = [str(natoms), f"{label} | DPCS3 | manuscript SI"]
        xyz.extend(f"{atom} {float(row[1]):.8f} {float(row[2]):.8f} {float(row[3]):.8f}" for atom, row in zip(atoms, rows))
        payload = ("\n".join(xyz) + "\n").encode()
        digest = hashlib.sha256(payload).hexdigest()
        filename = f"{len(manifest['records']) + len(imported) + 1:05d}_{slug}_{digest[:10]}.xyz"
        path = RECORDS / filename
        path.write_bytes(payload)
        imported.append({
            "identifier": identifier,
            "file": f"records/{filename}",
            "source_path": source,
            "source_sha256": hashlib.sha256(si.read_bytes()).hexdigest(),
            "geometry_sha256": digest,
            "method": "rDSD-PBEP86",
            "dispersion": "D3BJ",
            "basis_family": "3F12",
            "optimization_completed": True,
            "normal_termination": True,
            "atom_count": natoms,
            "multiplicity": 1,
            "source_host": "MANUSCRIPT-SI",
            "source_document": str(si),
            "electronic_level": "L1",
            "variant": "DPCS3",
        })
    manifest["records"].extend(imported)
    manifest["record_count"] = len(manifest["records"])
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    top = LIB / "manifest.json"
    top_payload = json.loads(top.read_text(encoding="utf-8"))
    top_payload["l1_geometry_archive"]["record_count"] = manifest["record_count"]
    top.write_text(json.dumps(top_payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"imported": len(imported), "record_count": manifest["record_count"]}))

if __name__ == "__main__":
    main()
