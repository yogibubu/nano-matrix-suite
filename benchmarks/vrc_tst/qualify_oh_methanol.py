"""Full angular VRC test on the already qualified public OH/methanol PES.

Frozen fragments, existing ORACLE/SMITH owners, no QM or new PES parameters.
The published scalar owner and its checked library are reused unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
from qualify_rigid_water import verify_host, save


def run(source, output):
    import numpy as np
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section, read_oracle_sonic_contract
    from matrix_fragments import write_fragment_build_section
    from matrix_oracle import write_oracle_sonic_contract_from_xyzin
    from matrix_smith import write_gic_definition_from_oracle_contract, read_gic_definition_from_xyzin
    from matrix_kinetics import compile_oracle_smith_surfaces, check_rigid_motion_invariance
    from qualify_oh_ch3oh_stationary import Surface, MASS
    host = verify_host()
    output.mkdir(parents=True, exist_ok=True)
    reference = json.loads((source/'input/RC.json').read_text())
    xyz = np.array(reference['xyz_A'])
    coordinate = output/'complex.xyzin'
    if not coordinate.exists():
        plain = output/'complex.xyz'
        plain.write_text('8\nPublic OH + methanol complex; frozen fragments\n'+
            '\n'.join(s+' '+' '.join(f'{v:.16g}' for v in row)
                for s, row in zip(['C', 'O', 'H', 'H', 'H', 'H', 'O', 'H'], xyz))+'\n')
        preprocess_to_enriched_xyz(plain, coordinate)
        write_fragment_build_section(coordinate)
        write_validation_section(coordinate)
    try:
        contract = read_oracle_sonic_contract(coordinate)
    except ValueError:
        write_oracle_sonic_contract_from_xyzin(coordinate)
        contract = read_oracle_sonic_contract(coordinate)
    try:
        definition = read_gic_definition_from_xyzin(coordinate)
    except ValueError:
        write_gic_definition_from_oracle_contract(coordinate)
        definition = read_gic_definition_from_xyzin(coordinate)
    radii = [3., 3.5, 4., 4.5, 5., 6., 8.]
    binding = compile_oracle_smith_surfaces(contract, definition, MASS, radii)
    scalar = Surface(source/'runtime/energy.dylib')
    far_values = []
    for axis in np.eye(3):
        far = xyz.copy(); far[6:] += 300*axis
        far_values.append(scalar(far))
    zero = float(np.mean(far_values))
    identity = hashlib.sha256(scalar.path.read_bytes()+xyz.tobytes()+np.float64(zero).tobytes()).hexdigest()
    def interaction(batch):
        return np.array([scalar(point)-zero for point in batch])
    interaction.potential_id = identity
    invariance = check_rigid_motion_invariance(interaction, xyz[None])
    settings = dict(seed=714, min_power=8, max_power=12, replicates=4,
        relative_tolerance=.03, production_settings=dict(min_power=10,
            max_power=14, replicates=8, relative_tolerance=.01))
    started = time.monotonic()
    result = binding.search(interaction, [200., 300., 500.], potential_id=identity,
        rotationally_invariant=True,
        engine_settings=dict(cache_directory=output/'cache', batch_size=256), **settings)
    from matrix_kinetics.vrc_cli import _jsonable
    save(output/'search.json', _jsonable(result))
    from qualify_rigid_water import tensor_flux
    last = [None, None]
    def repeated_model(batch):
        # The existing independent two-potential quadrature is reused without
        # evaluating the identical source twice on each orientation slice.
        if last[0] is not batch:
            last[:] = [batch, interaction(batch)]
        return last[1]
    references = {}
    for index in sorted(set(result['selected_indices'])):
        previous = None
        for ng, np_ in [(6, 8), (8, 12), (10, 16)]:
            target = output/f'product-{index}-{ng}-{np_}.json'
            if target.exists():
                check = json.loads(target.read_text())
            else:
                check = tensor_flux(binding, repeated_model, repeated_model,
                    index, [200., 300., 500.], ng, np_)
                save(target, check)
            rates = np.array(check['rates_cm3_molecule_s'][0])
            if previous is not None:
                change = float(np.max(abs(rates/previous-1)))
                if change < .005:
                    break
            previous = rates
        references[index] = dict(rates_cm3_molecule_s=rates.tolist(),
            last_relative_change=change, n_gauss=ng, n_phi=np_)
    selected_reference = [references[index]['rates_cm3_molecule_s'][i]
        for i, index in enumerate(result['selected_indices'])]
    discrepancy = np.array(result['rates_cm3_molecule_s'])/selected_reference-1
    save(output/'summary.json', dict(host=host, coordinate_id=binding.coordinate_id,
        potential_id=identity, coordinate_provenance=binding.provenance,
        fragment_atoms=binding.fragment_atoms,
        rigid_motion_check=invariance, asymptote_hartree=zero,
        asymptote_orientation_spread_hartree=float(np.ptp(far_values)),
        source_calls_this_run=scalar.calls, elapsed_seconds=time.monotonic()-started,
        numerical_search=_jsonable(result), new_electronic_jobs=0,
        independent_product=references,
        selected_reference_rates_cm3_molecule_s=selected_reference,
        maximum_qmc_product_relative_difference=float(max(abs(discrepancy))),
        product_converged=all(v['last_relative_change']<.005 for v in references.values()),
        timing_scope='resumable search with cached energies; independent product controls included',
        source='existing public CH5O2_VBMM_2023 scalar PES',
        scope='frozen ORACLE contact entrance flux, not stabilized association or total product rate'))
    print(json.dumps(_jsonable(result), indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); run(a.source, a.output)
