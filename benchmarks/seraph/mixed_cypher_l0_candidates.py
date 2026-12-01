"""Reduce mixed-solvent Pareto records by chemical family and write L0 inputs."""
from __future__ import annotations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(source))
from matrix_chem import read_xyz_atoms_coords


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--solute", type=Path, required=True)
    parser.add_argument("--water", type=Path, required=True)
    parser.add_argument("--ammonia", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    solute_elements, solute, _ = read_xyz_atoms_coords(args.solute)
    water_elements, _water, _ = read_xyz_atoms_coords(args.water)
    ammonia_elements, _ammonia, _ = read_xyz_atoms_coords(args.ammonia)
    records = []
    for path in sorted(args.input.glob("seed_*_pareto.json")):
        records.extend(json.loads(path.read_text()))
    families = {}
    for record in records:
        key = tuple(record["family_descriptor"])
        incumbent = families.get(key)
        if incumbent is None or float(record["energy_hartree"]) < float(incumbent["energy_hartree"]):
            families[key] = record
    summary = []
    all_elements = tuple(solute_elements) + tuple(water_elements) + tuple(ammonia_elements)
    for index, (descriptor, record) in enumerate(sorted(families.items()), start=1):
        name = f"family_{index:02d}"
        xyz = args.output / f"{name}.xyz"
        coordinates = record["xyz_coordinates_angstrom"]
        lines = [str(len(all_elements)), f"mixed CYPHER medoid {descriptor}"]
        lines.extend(f"{symbol} {row[0]:.10f} {row[1]:.10f} {row[2]:.10f}" for symbol, row in zip(all_elements, coordinates, strict=True))
        xyz.write_text("\n".join(lines) + "\n")
        inp = args.output / f"{name}.inp"
        inp.write_text("! PBE0 D3BJ def2-TZVP Opt\n%pal nprocs 4 end\n* xyz 0 1\n" + "\n".join(lines[2:]) + "\n*\n")
        summary.append({"family": name, "descriptor": list(descriptor), "energy_hartree": record["energy_hartree"], "xyz": str(xyz), "input": str(inp)})
    (args.output / "cypher_l0_manifest.json").write_text(json.dumps({"schema": "matrix.seraph.mixed.cypher-l0.v1", "families": summary}, indent=2) + "\n")
    print(args.output / "cypher_l0_manifest.json")


if __name__ == "__main__":
    main()
