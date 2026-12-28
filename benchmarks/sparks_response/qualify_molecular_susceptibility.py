"""Reconstruct molecular chi with SPARKS from uncontracted reference H/S/sources.

The independent outgoing Green function and target occupied projectors are
tested before screening. Shared quadrature integrals define identical physical
inputs. The driver does not read a reference chi when constructing its result.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import eigh
from scipy.interpolate import BSpline

from matrix_sparks.execution import require_compute_host
from matrix_sparks.continuum import SpectralSternheimerResponse, CoulombResponseBoundary, screen_response
from matrix_sparks.continuum.response_boundary import CoulombSampleBoundary
from matrix_sparks.reference.tiresia.operator_data import read_operators, read_vector
from matrix_sparks.reference.tiresia.continuum_data import read_continuum
from matrix_sparks.reference.tiresia.response_data import read_response_operators, read_response_source
from matrix_sparks.reference.tiresia.overlays.response_export import read_screening_export, read_serial_kernel_archive


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--static-reference', type=Path, required=True)
    p.add_argument('--photon-energies', type=float, nargs='+', required=True)
    p.add_argument('--projector-counts', type=int, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sample-boundary', action='store_true')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    host = require_compute_host(); start = perf_counter()
    reference = read_continuum(a.static_reference/'fort.20')
    groups = defaultdict(list)
    for f in sorted(a.directory.glob('response-source-*.bin')):
        row = read_response_source(f)
        if row['dipole'] in (2, 3):
            groups[row['target_symmetry'], row['dipole']].append(row)
    owners = []; spaces = []; vector_index = 1
    for symmetry, count in enumerate(a.projector_counts, 1):
        raw = read_response_operators(a.directory/f'response-operators-{symmetry:04d}.bin')
        old = read_operators(a.static_reference, symmetry)
        vector = read_vector(a.static_reference/f'eq-vector-{vector_index:05d}.bin')
        vector_index += len(reference.frames)
        b, derivative = vector.boundary_operators()
        if not np.allclose(raw['strong_hamiltonian'], old.strong_hamiltonian, rtol=0, atol=2e-11):
            raise ValueError('Raw response and checked static Hamiltonians differ')
        h = raw['strong_hamiltonian'] + .5*b@derivative.T
        asymmetry = np.linalg.norm(h-h.T)
        if asymmetry > 1e-9:
            raise ValueError('Bloch Hamiltonian is not symmetric')
        if count:
            eps, c = eigh(h, raw['overlap'], subset_by_index=(0, count-1), check_finite=False)
        else:
            eps = np.empty(0); c = np.empty((len(h), 0))
        boundary = CoulombResponseBoundary(b, raw['knots'][-1]+raw['asymptotic_shift'],
                                           raw['angular_momenta'], raw['charge'])
        if a.sample_boundary:
            nodes = np.unique(raw['knots'])[-3:-1]
            nr = int(raw['radial_counts'][0])
            radial = BSpline(raw['knots'], np.eye(nr+1), raw['degree'])(nodes)[:, 1:]
            samples = np.zeros((2, len(raw['angular_momenta']), len(h)))
            for channel in range(len(raw['angular_momenta'])):
                samples[:, channel, channel*nr:(channel+1)*nr] = radial
            boundary = CoulombSampleBoundary(b, samples, nodes+raw['asymptotic_shift'],
                                              raw['angular_momenta'], raw['charge'])
        spaces.append(dict(symmetry=symmetry, dimension=len(h), projected_states=count,
                           projected_energies_hartree=eps.tolist(), h_asymmetry=float(asymmetry)))
        for dipole in (2, 3):
            rows = groups[symmetry, dipole]
            if not rows:
                continue
            poles = np.array([r['energy'] for r in rows])
            occ = np.array([r['occupation'] for r in rows])
            source = np.array([r['sources'] for r in rows])
            owner = SpectralSternheimerResponse(h, raw['overlap'], c, poles, occ, source,
                                                boundary=boundary, projection_energies_hartree=eps)
            owners.append((dipole, owner))
    rows = []; index = 1
    kernels = None
    for omega in a.photon_energies:
        computed = {}
        for dipole, owner in owners:
            chi = owner.evaluate(omega)
            if dipole in computed:
                computed[dipole] += chi
            else:
                computed[dipole] = chi
        refs = [read_screening_export(a.directory/f'response-{i:06d}.bin') for i in (index, index+1)]
        index += 2
        if kernels is None:
            sizes = {r['dipole']:len(r['chi']) for r in refs}
            kernels = read_serial_kernel_archive(a.directory/'fort.35', [sizes[3],sizes[2],sizes[3]])
        for ref in refs:
            dip = ref['dipole']; chi = computed[dip]
            relative = np.linalg.norm(chi-ref['chi'])/np.linalg.norm(ref['chi'])
            result = screen_response(chi, kernels[dip-1], ref['external_potential'])
            vdiff = np.linalg.norm(result.effective_potential-ref['effective_potential'])/np.linalg.norm(ref['effective_potential'])
            rows.append(dict(photon_energy_hartree=omega, dipole=dip,
                              susceptibility_relative_difference=float(relative),
                              effective_potential_relative_difference=float(vdiff),
                              susceptibility_imaginary_relative_difference=float(
                                  np.linalg.norm(chi.imag-ref['chi'].imag)/max(np.linalg.norm(ref['chi'].imag),1e-100))))
            np.savez_compressed(a.output.with_name(a.output.stem+f'-{omega:.4f}-d{dip}.npz'), chi=chi,
                                effective_potential=result.effective_potential)
        a.output.write_text(json.dumps(dict(host=str(host), seconds=perf_counter()-start,
                                           spaces=spaces, results=rows), indent=2)+'\n')
    print(a.output.read_text())


if __name__ == '__main__':
    main()
