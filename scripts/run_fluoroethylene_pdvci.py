"""Existing PDVCI cycle on the common deterministic native kinetic operator.

The equilibrium-frame polynomial DMS is a selection control. Its unexpanded
native-frame residual must be contracted before any final IR claim.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_polyspherical_field import NativeFluoroethyleneField
from prepare_fluoroethylene_deterministic import potential_products
from validate_coupled_adaptive_fluoroethylene import FiniteOperator
from matrix_trinity.polyspherical_kinetic import (ModalProduct, pdvci_operator_from_modal_products,
                                                contract_modal_product_blocks)
from matrix_trinity.reference_consistent_composite import pullback_potential_jet
from matrix_pdvci import (ContractedModeBasis, ProductSymmetry, product_states, DressedSelectionSettings,
    solve_dressed_selected_vci, dressed_transition_matrix)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--cutoff', type=float, default=6000.)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--workspace-gib',type=int,default=96)
    p.add_argument('--blocks', type=Path)
    p.add_argument('--roots',type=int,default=8)
    p.add_argument('--complete-candidate-reference',action='store_true',
        help='PDVCI with the complete finite candidate block retained; benchmark only')
    p.add_argument('--spectrum-only',action='store_true',
        help='Complete-P basis control; defer the physical dipole calculation')
    a = p.parse_args()
    if a.spectrum_only and not a.complete_candidate_reference:
        p.error('--spectrum-only requires --complete-candidate-reference')
    if not 1<=a.workspace_gib<=192:
        p.error('frozen campaign workspace range is 1--192 GiB')
    host = require_compute_host()
    model = pickle.loads((a.model/'modal_operators.pkl').read_bytes())
    block_data = pickle.loads((a.blocks/'block_operators.pkl').read_bytes()) if a.blocks else None
    output = (a.blocks if a.blocks else a.model)/f'pdvci_E{a.cutoff:g}'
    output.mkdir(exist_ok=True)
    field = NativeFluoroethyleneField(a.campaign, model['field_label'])
    field_file = a.campaign/f"field_{model['field_label']}.npz"
    data = np.load(field_file)
    energies_list = block_data['block_energies_cm'] if block_data else model['cut_energies_cm']
    modes = tuple(ContractedModeBasis(str(i), 'correlated-native-block' if block_data else 'native-cut-modal', energies,
             len(energies), len(energies), block_data['block_vectors'][i].shape[0] if block_data else model['input_id']['grid'],
             {'identity': np.eye(len(energies))}) for i, energies in enumerate(energies_list))
    states = product_states(modes, use_virtual_space=True, energy_cutoff_cm=a.cutoff,
                            maximum_total_quanta=None if block_data else 10)
    identity = dict(model_sha256=hashlib.sha256((a.model/'modal_operators.pkl').read_bytes()).hexdigest(),
                    field_sha256=hashlib.sha256(field_file.read_bytes()).hexdigest(),
                    state_order_sha256=hashlib.sha256(np.array(states, dtype='<i8').tobytes()).hexdigest())
    if block_data:
        identity['block_basis_sha256'] = hashlib.sha256((a.blocks/'block_operators.pkl').read_bytes()).hexdigest()
    identity_file = output/'source_identity.json'
    if identity_file.exists() and json.loads(identity_file.read_text()) != identity:
        raise ValueError('Preserve the previous source matrices; frozen molecular inputs differ')
    identity_file.write_text(json.dumps(identity, indent=2)+'\n')
    def save_array(file, value):
        temporary = file.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            np.save(stream, value)
        temporary.replace(file)
    print('PDVCI_CANDIDATES', len(states), a.cutoff, flush=True)
    hterms = block_data['operators']['hamiltonian'] if block_data else model['kinetic']['hamiltonian']+model['potential']
    operator = pdvci_operator_from_modal_products(hterms, modes)
    start = time.monotonic()
    hfile = output/'source_hamiltonian.npy'
    if hfile.exists():
        h = np.load(hfile)
        print('RESUMED_SOURCE_H', flush=True)
    else:
        h = operator.compiled_matrix(states, workers=a.workers, maximum_workspace_bytes=a.workspace_gib*1024**3)
        save_array(hfile, h)
        print('SOURCE_H_SECONDS', time.monotonic()-start, flush=True)
    properties = []
    rotation = field.values(field.native_reference)[2][0]
    source_map = model['normal_map']
    maps = [source_map]+[np.zeros((12,)*(r+1)) for r in range(2, 5)]
    for component in (() if a.spectrum_only else range(3)):
        file = output/f'polynomial_selection_control_{component}.npy'
        if file.exists():
            matrix = np.load(file)
        else:
            source = [np.einsum('a,a...->...', rotation[component], data[f'dipole{k}_debye'])
                      if f'dipole{k}_debye' in data else np.zeros((12,)*k) for k in range(5)]
            jet = pullback_potential_jet(source, maps)
            terms = potential_products(jet, model['axes'])+[ModalProduct(float(jet[0]), ())]
            if block_data:
                terms = contract_modal_product_blocks(terms,
                          [len(e) for e in model['cut_energies_cm']], block_data['groups'], block_data['block_vectors'])
            control = pdvci_operator_from_modal_products(terms, modes)
            matrix = control.compiled_matrix(states, workers=a.workers, maximum_workspace_bytes=a.workspace_gib*1024**3)
            save_array(file, matrix)
        properties.append(FiniteOperator(matrix, states, operator.modes))
    characters = []
    for i, axis in enumerate(model['axes'] if not block_data else []):
        signs = np.ones(axis['values'].shape[1], int)
        if i >= 9:
            parity = np.diag(axis['values'].T@axis['values'][::-1])
            if np.max(abs(abs(parity)-1)) > 1e-8:
                raise ValueError('Native torsional modals have no qualified reflection character')
            signs = np.sign(parity).astype(int)
        characters.append(tuple((int(s),) for s in signs))
    if block_data:
        characters = [tuple((int(s),) for s in signs) for signs in block_data['block_characters']]
    symmetry = ProductSymmetry(tuple(characters), () if a.spectrum_only else ((1,), (-1,), (1,)))
    saved = FiniteOperator(h, states, operator.modes)
    settings = DressedSelectionSettings(roots=a.roots, maximum_iterations=40, promotion_batch=64,
         energy_score_threshold_cm=1e-5, wavefunction_weight_threshold=1e-10,
         property_strength_threshold=1e-12, energy_convergence_cm=1e-7, workers=4)
    settings_file = output/'selection_settings.json'
    if settings_file.exists() and json.loads(settings_file.read_text()) != asdict(settings):
        raise ValueError('Preserve previous PDVCI state checkpoint; selection settings differ')
    settings_file.write_text(json.dumps(asdict(settings), indent=2)+'\n')
    checkpoint = output/'pdvci_states.pkl'
    if checkpoint.exists():
        result = pickle.loads(checkpoint.read_bytes())
        if result.states != states:
            raise ValueError('PDVCI state checkpoint ordering differs')
        print('RESUMED_COMPLETED_PDVCI_CYCLE', flush=True)
    else:
        initial=states if a.complete_candidate_reference else states[:96]
        result = solve_dressed_selected_vci(saved, states, initial, settings=settings,
                        selection_properties=tuple(properties), symmetry=symmetry)
        temp = checkpoint.with_suffix('.tmp')
        temp.write_bytes(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
        temp.replace(checkpoint)
    strength = (sum(abs(dressed_transition_matrix(op, result, character=character))**2
                   for op, character in zip(properties, symmetry.property_characters))
                if properties else None)
    residuals=np.linalg.norm(h@result.approximate_wavefunctions
                            -result.approximate_wavefunctions*result.energies_cm,axis=0)
    report = dict(host=host, method='PDVCI', variational_eigensolver='existing block_eigh',
                  kinetic_owner='matrix_trinity.polyspherical_kinetic',
                  field_sha256=hashlib.sha256(field_file.read_bytes()).hexdigest(),
                  candidates=len(states), selected=len(result.variational_indices),
                  pdvci_cycle_converged=result.converged, origins_cm=(result.energies_cm-result.energies_cm[0]).tolist(),
                  finite_candidate_eigen_residuals_cm=residuals.tolist(),
                  residual_scope='original SOP projected onto the finite candidate list; omitted configurations not bounded',
                  selection_control_strength_D2=None if strength is None else strength[0].tolist(),
                  native_dipole_residual_included=False, molecular_intensity_accepted=False,
                  seconds=time.monotonic()-start, settings=asdict(settings),
                  iterations=[asdict(row) for row in result.iterations])
    def serial(value):
        if isinstance(value, np.ndarray): return value.tolist()
        raise TypeError(type(value).__name__)
    (output/'pdvci_report.json').write_text(json.dumps(report, indent=2, default=serial)+'\n')
    print('PDVCI_CYCLE', len(result.variational_indices), result.converged, report['origins_cm'], flush=True)


if __name__ == '__main__':
    main()
