"""Finite charge-free interfragment fit on the existing OH/methanol PES.

This qualifies the nonbonded form before acquiring MC-PDFT data. Rigid-fragment
targets exclude intramolecular variations; it is not an MC-PDFT-trained PES.
"""
import argparse
import hashlib
from pathlib import Path
import json
from qualify_rigid_water import verify_host, save


def run(a):
    host = verify_host()
    import numpy as np
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_kinetics import compile_oracle_smith_surfaces
    from matrix_architect.capture_refit import fit_interfragment_inverse_powers
    from qualify_oh_ch3oh_stationary import Surface, MASS
    a.output.mkdir(parents=True, exist_ok=True)
    coordinate = a.coordinates
    contract = read_oracle_sonic_contract(coordinate)
    radii = [2.5, 3., 4., 5., 6., 8.]
    binding = compile_oracle_smith_surfaces(contract,
        read_gic_definition_from_xyzin(coordinate), MASS, radii)
    scalar = Surface(a.source/'runtime/energy.dylib')
    reference = np.array(json.loads((a.source/'input/RC.json').read_text())['xyz_A'])
    far = reference.copy(); far[6:] += [0., 0., 300.]
    zero = scalar(far)
    parent = list(range(len(MASS)))
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    # Merge only actual equivalence records in the frozen ORACLE contract.
    for domain in contract.local_perception_domains:
        for eq in domain.equivalence_classes:
            for i in eq.members[1:]:
                parent[root(i-1)] = root(eq.members[0]-1)
    pairs = tuple((i-1, j-1) for i in binding.fragment_atoms[0] for j in binding.fragment_atoms[1])
    labels = [(root(i), root(j)) for i, j in pairs]
    unique = list(dict.fromkeys(labels)); groups = tuple(unique.index(v) for v in labels)
    data = a.observations or a.output/'observations.npz'
    source_id = hashlib.sha256(scalar.path.read_bytes()+coordinate.read_bytes()).hexdigest()
    if data.exists():
        z = np.load(data)
        if str(z['source_id']) != source_id:
            raise ValueError('saved data do not belong to this frozen PES/coordinate source')
        xyz, energy, held = z['xyz_A'], z['energy_hartree'], z['validation_indices']
    else:
        xyzs, energies, helds = [], [], []
        for is_validation, seed, power in ((False, 6812, 8), (True, 9913, 7)):
            def acquire(batch):
                offset = sum(len(v) for v in energies)
                values = np.array([scalar(x)-zero for x in batch])
                xyzs.append(batch.copy()); energies.append(values)
                if is_validation:
                    helds.extend(range(offset, offset+len(values)))
                return values
            engine = binding.engine(acquire, potential_id=source_id,
                                    rotationally_invariant=True, batch_size=256)
            for surface in binding.surfaces:
                for i in range(len(surface)):
                    engine._samples(surface, seed, i, power)
        xyz, energy = np.concatenate(xyzs), np.concatenate(energies)
        held = np.array(helds, int)
        np.savez_compressed(data, xyz_A=xyz, energy_hartree=energy,
            validation_indices=held, source_id=source_id)
    scale = 1000./219474.6313705
    weights = 1/(1+np.maximum(energy,0)/scale)**2
    powers = (6,7,8,9,10,11,12,14,16)
    signs = (-1,0,0,0,0,0,0,0,1)
    model, report = fit_interfragment_inverse_powers(xyz, energy,
        pairs=pairs, pair_groups=groups, validation_indices=held,
        provenance='existing CH5O2_VBMM_2023 frozen-fragment interaction: '+source_id,
        observation_weights=weights, tolerance_hartree=10./219474.6313705,
        powers=powers, coefficient_signs=signs, regularization=1.e-10)
    prediction = model(xyz)
    mask = np.zeros(len(energy), bool); mask[held] = True
    # Report all observations and the low-energy sector separately, without
    # dropping high-energy samples from the fit or reusing validation to fit.
    report['validation_below_1000cm'] = dict(count=int(sum(mask & (energy < scale))),
        rms_cm=float(np.sqrt(np.mean(((prediction-energy)[mask & (energy < scale)]*219474.6313705)**2))))
    report.update(host=host, source_id=source_id, source_calls_this_run=scalar.calls,
        new_electronic_jobs=0, source='published analytic PES; not MC-PDFT',
        radii_angstrom=radii, physical_pair_count=len(pairs), pair_group_count=len(unique),
        pair_group_owner='frozen ORACLE local equivalence records only',
        coefficients_hartree=model.coefficients_hartree.tolist(),
        pairs=pairs, pair_groups=groups, powers=model.powers,
        reference_distance_angstrom=model.reference_distance_angstrom,
        intramolecular_scope='frozen fragments, constant intramolecular reference removed',
        asymptote_scope='source-surface R^-6 attraction and repulsive highest power; not a physical dipolar electronic calibration',
        observation_weight_rule='1/(1+max(interaction_energy,0)/1000cm^-1)^2')
    np.savez_compressed(a.output/'comparison.npz', reference_hartree=energy,
        predicted_hartree=prediction, validation_indices=held)
    save(a.output/'fit.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('coordinates', 'source', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--observations',type=Path)
    run(p.parse_args())
