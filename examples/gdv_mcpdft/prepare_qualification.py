"""Prepare matched-basis native inputs for remote qualification only."""

from pathlib import Path
import socket
import sys
from pyscf import gto

if socket.gethostname() != "oracle.sns.it":
    raise RuntimeError("Prepare this qualification on Oracle.")
root = Path(sys.argv[1])
source = (root / "water_states.gjf").read_text()
source = source.split("\n0.3333333333333333", 1)[0] + "\n"
source = source.replace("/STO-3G", "/Gen")
lines = []
for symbol in ["O", "H"]:
    lines.append(f"{symbol} 0")
    for shell in gto.basis.load("sto-3g", symbol):
        lines.append(f"{'SPDF'[shell[0]]} {len(shell) - 1} 1.0")
        lines += [" ".join(f"{v:.17e}" for v in primitive) for primitive in shell[1:]]
    lines.append("****")
source += "\n".join(lines) + "\n\n" + ("0.3333333333333333 " * 2) + "0.3333333333333334\n\n"
folder = root / "water_matched_final"
folder.mkdir(exist_ok=True)
path = folder / "input.gjf"
if path.exists() and path.read_text() != source:
    raise RuntimeError("Do not overwrite a different qualification input.")
path.write_text(source)
print(folder)
