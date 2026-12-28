#!/usr/bin/env python3
"""Check resolved shape selection and automatic chemical-channel conservation."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from matrix_architect.capture_protocol import load_qualified_capture_field
from matrix_chem import read_molecular_symmetry, read_oracle_sonic_contract
from matrix_kinetics.vrc_cli import _jsonable
from matrix_kinetics.vrc_coordinates import compile_oracle_smith_surfaces
from matrix_kinetics.vrc_resolved import variational_resolved_flux
from matrix_kinetics.vrc_shapes import angular_shape_candidates, angular_shape_directions
from matrix_oracle import reaction_contacts_from_request
from matrix_smith import read_gic_definition_from_xyzin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())

    def path(name):
        return args.request.parent/request[name]

    for key, digest in request['input_sha256'].items():
        if sha256(path(key).read_bytes()).hexdigest() != digest:
            raise ValueError(f'changed scientific input {key}')
    field, _ = load_qualified_capture_field(path('model'), path('qualification'))
    source = path('coordinate_file')
    oracle = read_oracle_sonic_contract(source)
    contacts = reaction_contacts_from_request(oracle, json.loads(path('reaction_contacts').read_text()))
    radii = request['radii_angstrom'][2:10:3]
    binding = compile_oracle_smith_surfaces(oracle, read_gic_definition_from_xyzin(source),
        request['masses_amu'], radii, reaction_contacts=contacts,
        symmetry_operations=read_molecular_symmetry(source).operations)
    engine = binding.engine(field, potential_id=field.potential_id, rotationally_invariant=True,
                            batch_size=1024)
    directions = angular_shape_directions(binding.fragments, binding.fragment_atoms, binding.symmetry_operations)
    lower = max((min(p['response']['radii']) for p in field.record.get('contact_scan_patches', [])), default=0.)
    family, metadata, shapes = angular_shape_candidates(binding.surfaces, None, directions, [.03, .06],
        support=lambda fs: all(f.minimum_radius_angstrom >= lower for f in fs))
    energies, shells = [200., 500., 900., 1600.], [0, 20, 40, 80]
    kwargs = dict(reference=request['energy_reference'], seed=31984, power=9, replicates=6,
                  shell_integration='analytic', angular_sampling='balanced-inertia',
                  pilot_min_power=7, pilot_relative_tolerance=.005, retain_contact_contributions=True)
    baseline = variational_resolved_flux(engine, binding.surfaces, energies, shells, **kwargs)
    varied = variational_resolved_flux(engine, family, energies, shells, surface_metadata=metadata,
                                     baseline_surface_count=len(binding.surfaces), **kwargs)
    channels = binding.domain_partition.aggregate(varied.replicate_contact_crp, axis=1)
    np.testing.assert_allclose(sum(channels.values()), varied.replicate_crp, rtol=1.e-12)
    assert all(np.any(value > 0.) for value in channels.values())
    selected = np.asarray(varied.provenance['selected_surface_indices'])
    assert np.any(selected >= len(binding.surfaces))
    paired = varied.replicate_crp-baseline.replicate_crp
    record = dict(reference=varied.reference, potential_id=field.potential_id, energies_cm=energies,
        J=shells, radial_candidates_A=radii, baseline=baseline.crp, varied=varied.crp,
        paired_twice_standard_error=2*paired.std(0, ddof=1)/np.sqrt(len(paired)),
        selected_surface=selected, shape_proposals=shapes,
        channel_counts={key: value.mean(0) for key, value in channels.items()},
        channel_sum_max_absolute_residual=np.max(abs(sum(channels.values())-varied.replicate_crp)),
        domains=binding.domain_partition.to_dict())
    args.output.write_text(json.dumps(_jsonable(record), indent=2)+'\n')


if __name__ == '__main__':
    main()
