"""Compare absorptive Sternheimer response with normalized outgoing amplitudes."""

import argparse
import json
from pathlib import Path
import numpy as np
from matrix_sparks.execution import require_compute_host
from matrix_sparks.continuum import (
    assemble_sparse_radial,
    solve_bound_state,
    GalerkinSternheimerResponse,
    CoulombResponseBoundary,
    SparseResolventBackend,
    coulomb_boundary,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
if args.output.exists():
    raise FileExistsError(args.output)
host = require_compute_host()
knots = np.linspace(0.0, 32.0, 215)
l = np.array([0, 1])


def potential(r):
    return -np.eye(2)[None, :, :] / r[:, None, None]


def source(r):
    result = np.zeros((len(r), 2, 1))
    result[:, 1, 0] = 2 / np.sqrt(3) * r * r * np.exp(-r)
    return result


ops = assemble_sparse_radial(knots, l, potential, source=source)
bound = solve_bound_state(ops)
response = GalerkinSternheimerResponse(
    ops.hamiltonian,
    ops.overlap,
    bound.coefficients.ravel()[:, None],
    [bound.energy],
    [1.0],
    ops.sources[None, :, :],
    boundary_self_energy=CoulombResponseBoundary(ops.boundary, ops.radius, l, 1.0),
)
continuum = SparseResolventBackend(ops.hamiltonian, ops.overlap, ops.boundary, ops.sources)
rows = []
for e in (0.03, 0.2, 1.0):
    photon = e - bound.energy
    chi = response.evaluate(photon)[0, 0]
    amp = continuum.evaluate(e, coulomb_boundary(e, ops.radius, l, 1.0)).amplitudes
    strength = float(np.sum(abs(amp) ** 2))
    absorptive_strength = float(-chi.imag / np.pi)
    relative = abs(absorptive_strength / strength - 1)
    if relative > 2e-7:
        raise AssertionError((e, relative, chi, strength))
    rows.append(
        dict(
            electron_energy_hartree=e,
            photon_energy_hartree=photon,
            outgoing_strength=strength,
            response_strength=absorptive_strength,
            relative_difference=relative,
            diagnostics=response.last_diagnostics,
        )
    )
args.output.write_text(
    json.dumps(
        dict(
            host=str(host),
            bound_energy_hartree=bound.energy,
            radial_functions=ops.basis.size,
            rows=rows,
        ),
        indent=2,
    )
    + "\n"
)
print(args.output.read_text())
