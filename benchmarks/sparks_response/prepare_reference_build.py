"""Build an isolated read-only response exporter using existing reference objects."""

import argparse, json, subprocess
from pathlib import Path
from matrix_sparks.execution import require_compute_host
from matrix_sparks.reference.tiresia.build import portable_source
from matrix_sparks.reference.tiresia.overlays.response_export import prepare_response_export

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--objects", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--compiler", type=Path, required=True)
parser.add_argument("--scalapack", type=Path, required=True)
parser.add_argument("--blas", type=Path, required=True)
args = parser.parse_args()
host = require_compute_host()
args.output.mkdir(parents=True, exist_ok=False)
record = prepare_response_export(args.source, args.output / "overlay")
patched = []
for original in ("mpichi_s1_M", "partial_2_M", "mpihomog_2_M"):
    src = args.output / "overlay" / (original + ".f90")
    src.write_text(portable_source(src.read_text()))
    obj = args.output / (original + ".o")
    subprocess.run(
        [
            str(args.compiler),
            "-O3",
            "-ffree-line-length-none",
            "-I",
            str(args.objects),
            "-J",
            str(args.output),
            "-c",
            str(src),
            "-o",
            str(obj),
        ],
        check=True,
    )
    patched.append(obj)
objects = [p for p in sorted(args.objects.glob("*.o")) if p.name not in {p.name for p in patched}]
command = [
    str(args.compiler),
    "-o",
    str(args.output / "lcaompi-response-export.exe"),
    *map(str, objects + patched),
    str(args.scalapack),
    str(args.blas),
    "-lpthread",
    "-lm",
]
subprocess.run(command, check=True)
record.update(host=str(host), link_command=command)
(args.output / "build.json").write_text(json.dumps(record, indent=2) + "\n")
