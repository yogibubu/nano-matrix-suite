#!/usr/bin/env python3
"""Qualify a complete GDV Dyson import and its SPARKS dipole-source bridge."""

import argparse
import hashlib
import json
import socket
from pathlib import Path

import numpy as np
from matrix_apoc import electronic_state_from_gaussian_fchk, read_gdv_ept_dysons
from matrix_sparks.continuum import AODysonOrbital, ProjectedDipoleSource, RealSphericalChannels


def qualify(log, checkpoint, frozen_core, method):
    state = electronic_state_from_gaussian_fchk(checkpoint)
    dysons = read_gdv_ept_dysons(log, state, frozen_core=frozen_core, method=method)
    channels = RealSphericalChannels([(l, m) for l in range(4) for m in range(-l, l + 1)])
    radii = np.linspace(0, 12, 121)
    rows = []
    for dyson in dysons:
        orbital = AODysonOrbital.from_apoc(dyson)
        source = ProjectedDipoleSource(channels, orbital)(radii)
        opposite = ProjectedDipoleSource(channels, lambda xyz: -orbital(xyz))(radii)
        assert np.all(np.isfinite(source)) and np.linalg.norm(source) > 0
        assert np.max(np.abs(source + opposite)) < 1e-12
        rows.append(
            dict(
                channel=dyson.channel,
                ionization_energy_ev=dyson.ionization_energy_ev,
                pole_strength=dyson.pole_strength,
                ao_norm_squared=dyson.norm_squared,
                norm_absolute_error=abs(dyson.norm_squared - dyson.pole_strength),
                source_shape=list(source.shape),
                source_norm=float(np.linalg.norm(source)),
                phase_linearity_max_error=float(np.max(np.abs(source + opposite))),
            )
        )
    return dict(
        host=socket.getfqdn(),
        method=method,
        frozen_core=frozen_core,
        sha256={str(p.name): hashlib.sha256(p.read_bytes()).hexdigest() for p in [log, checkpoint]},
        results=rows,
        status="Dyson import and dipole source qualified",
        limitation="Not a continuum convergence or FCHT calculation",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--frozen-core", type=int, required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not any(h in socket.getfqdn().lower() for h in ["oracle", "mac.homenet"]):
        raise SystemExit("Run qualification on Oracle or MAC-STUDIO")
    result = qualify(a.log, a.checkpoint, a.frozen_core, a.method)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
