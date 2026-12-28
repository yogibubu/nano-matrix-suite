"""Pointwise independent LibXC check of native Gaussian PBE components."""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import numpy as np
from pyscf import dft, lib

p = argparse.ArgumentParser()
p.add_argument("exe", type=Path)
p.add_argument("output", type=Path)
a = p.parse_args()
if socket.gethostname() != "oracle.sns.it":
    raise RuntimeError("Oracle required.")
lib.num_threads(2)
rng = np.random.default_rng(20261225)
rho = np.zeros((2, 4, 50))
rho[:, 0] = 10 ** rng.uniform(-8, 2, (2, 50))
rho[:, 1:] = rng.normal(size=(2, 3, 50)) * rho[:, 0, None, :] ** (4 / 3)
rho[1, :, 0:5] = 0
rho[0, :, 5:10] = 0
ra, rb = rho[:, 0]
ga = np.sum(rho[0, 1:] ** 2, axis=0)
gb = np.sum(rho[1, 1:] ** 2, axis=0)
gc = np.sum(rho[0, 1:] * rho[1, 1:], axis=0)
inputs = np.column_stack([ra, rb, ga, gb, gc])
text = str(len(inputs)) + "\n" + "\n".join(" ".join(f"{v:.17e}" for v in x) for x in inputs) + "\n"
out = subprocess.check_output([str(a.exe.resolve())], input=text, text=True)
native = np.array([list(map(float, x.replace("D", "E").split())) for x in out.splitlines()])
x = (ra + rb) * dft.libxc.eval_xc("GGA_X_PBE", rho, spin=1, deriv=0)[0]
c = (ra + rb) * dft.libxc.eval_xc("GGA_C_PBE", rho, spin=1, deriv=0)[0]
empty = np.zeros_like(rho[0])
cs = ra * dft.libxc.eval_xc("GGA_C_PBE", (rho[0], empty), spin=1, deriv=0)[0]
cs += rb * dft.libxc.eval_xc("GGA_C_PBE", (empty, rho[1]), spin=1, deriv=0)[0]
ref = np.column_stack([x, c, cs])
err = np.max(abs(native - ref), axis=0)
relative = np.max(abs(native - ref) / (1 + abs(ref)), axis=0)
result = dict(
    host=socket.gethostname(),
    points=len(inputs),
    components=["X", "C", "Css"],
    maximum_absolute_error=err.tolist(),
    maximum_scaled_error=relative.tolist(),
    status="PASS" if np.max(relative) < 2e-7 else "FAIL",
)
a.output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
if result["status"] != "PASS":
    raise RuntimeError("PBE kernel qualification failed.")
