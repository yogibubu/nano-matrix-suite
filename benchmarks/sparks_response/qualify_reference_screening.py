"""Compare effective potentials and complex source contractions on saved reference data."""

import argparse, json
from pathlib import Path
import numpy as np
from matrix_sparks.continuum import screen_response
from matrix_sparks.execution import require_compute_host
from matrix_sparks.reference.tiresia.overlays.response_export import (
    read_screening_export,
    read_vertex_export,
    read_serial_kernel_archive,
)

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--directory", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--photon-energies", type=float, nargs="+", required=True)
p.add_argument("--kernel-file", type=Path)
p.add_argument("--independent-prefix", type=Path,
               help="Reconstructed susceptibility NPZ prefix; reference chi is used only for comparison")
p.add_argument("--equivalent-dipole", action="append", default=[], help="Reference alias, e.g. 3:1")
a = p.parse_args()
if a.output.exists():
    raise FileExistsError(a.output)
host = require_compute_host()
groups = []
current = {}
rows = []
exports = [
    (path, read_screening_export(path)) for path in sorted(a.directory.glob("response-[0-9]*.bin"))
]
aliases = {int(x.split(":")[0]): int(x.split(":")[1]) for x in a.equivalent_dipole}
dimensions = {ref["dipole"]: len(ref["chi"]) for path, ref in exports}
for dip, source in aliases.items():
    dimensions[dip] = dimensions[source]
kernels = (
    read_serial_kernel_archive(a.kernel_file, tuple(dimensions[x] for x in (1, 2, 3)))
    if a.kernel_file
    else None
)
for path, ref in exports:
    dip = ref["dipole"]
    if dip in current:
        groups.append(current)
        current = {}
    chi = ref['chi']
    if a.independent_prefix is not None:
        omega = a.photon_energies[len(groups)]
        name = a.independent_prefix.with_name(a.independent_prefix.name+f'-{omega:.4f}-d{dip}.npz')
        with np.load(name, allow_pickle=False) as record:
            chi = record['chi'].copy()
    result = screen_response(
        chi,
        kernels[dip - 1] if kernels is not None else ref["kernel"],
        ref["external_potential"],
    )
    difference = np.linalg.norm(
        result.effective_potential - ref["effective_potential"]
    ) / np.linalg.norm(ref["effective_potential"])
    if difference > 1e-8:
        raise AssertionError((path.name, difference))
    current[dip] = (ref["native_effective_potential"][:, 0], result.effective_potential[:, 0])
    rows.append(
        dict(
            file=path.name,
            dipole=dip,
            dimension=len(ref["chi"]),
            relative_difference=float(difference),
            backward_error=result.backward_error,
        )
    )
if current:
    groups.append(current)
if len(groups) != len(a.photon_energies):
    raise ValueError("Photon list and exported response groups differ")
vertices = []
for path in sorted(a.directory.glob("vertex-*.bin")):
    ref = read_vertex_export(path)
    # partial's iprin=1 selects static DFT and iprin=2 selects TDDFT, not energy index.
    if ref["response_kind"] != 2:
        continue
    index = int(np.argmin(abs(np.asarray(a.photon_energies) - ref["photon_energy_hartree"])))
    if abs(a.photon_energies[index] - ref["photon_energy_hartree"]) > 1e-10:
        raise ValueError("Unmatched photon energy")
    group = groups[index]
    candidates = [
        (dip, pair)
        for dip, pair in group.items()
        if len(pair[0]) == len(ref["effective_potential"])
    ]
    matches = [
        (dip, pair)
        for dip, pair in candidates
        if np.allclose(pair[0], ref["effective_potential"], atol=1e-10, rtol=1e-10)
    ]
    if len(matches) != 1:
        raise ValueError(f"Ambiguous effective-field identity: {path}")
    dip, (reference, independent) = matches[0]
    contracted = ref["vertices"] @ independent
    relative = np.linalg.norm(contracted + ref["contracted"].conjugate()) / max(
        np.linalg.norm(ref["contracted"]), 1e-100
    )
    if relative > 1e-7:
        raise AssertionError((path.name, relative))
    vertices.append(
        dict(
            file=path.name,
            photon_energy_hartree=ref["photon_energy_hartree"],
            orbital=ref["orbital"],
            dipole=ref["dipole"],
            equivalent_screening_dipole=dip,
            relative_difference=float(relative),
        )
    )
record = dict(
    host=str(host),
    screening=rows,
    vertices=vertices,
    maximum_effective_potential_relative_difference=max(r["relative_difference"] for r in rows),
    maximum_vertex_contraction_relative_difference=max(r["relative_difference"] for r in vertices),
    scope=("Independent molecular chi with shared kernel/vertices; complex screening and contractions"
           if a.independent_prefix else
           "Shared molecular chi/kernel/vertices; independent complex screening and contractions"),
)
a.output.write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps({k: v for k, v in record.items() if k not in ("vertices", "screening")}, indent=2))
