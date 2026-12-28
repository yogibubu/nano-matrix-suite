"""Compose certified stationary fields and the five frozen path Hessians.

The new ARCHITECT adiabatic constructor combines physical ZAFF parents.
Published-PES source geometries, energies and Hessian observations are reused;
neither reference rates nor withheld path derivatives determine the fit.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import socket
import sys

import numpy as np

from refit_stationary_zaff_hierarchy import configure, save, digest, stationary_geometry
from validate_stationary_zaff_hierarchy import load_fit


class ParentAdapter:
    """Normalize the shared invariant field's point to the owner's E/G/H type."""
    def __init__(self, field):
        self.field = field

    def __getattr__(self, name):
        return getattr(self.field, name)

    def __call__(self, xyz):
        from matrix_architect.model import ArchitectEvaluation
        p = self.field(xyz)
        return ArchitectEvaluation(p.energy_hartree, p.gradient_hartree_per_bohr,
            p.hessian_hartree_per_bohr2, ('energy', 'gradient', 'hessian'))


class ActiveParent:
    """Skip only parents whose complete partition two-jet is exactly zero."""
    def __init__(self, field, index, weight_jet):
        self.field, self.index, self.weights = field, index, weight_jet

    def __getattr__(self, name):
        return getattr(self.field, name)

    def __call__(self, xyz):
        from matrix_architect.model import ArchitectEvaluation
        w, i = self.weights(xyz), self.index
        if (w.values[i] == 0. and not np.any(w.gradients_per_bohr[i])
                and not np.any(w.hessians_per_bohr2[i])):
            return ArchitectEvaluation(0., np.zeros(np.size(xyz)), np.zeros((np.size(xyz),)*2),
                ('energy', 'gradient', 'hessian'))
        return self.field(xyz)


class EmbeddedFragment:
    def __init__(self, field, indices, embedding):
        self.field, self.indices = field, np.asarray(indices, int)
        self.origin = field.reference.mean(axis=0)
        self.destination = np.asarray(embedding)[self.indices].mean(axis=0)
        u, _, vt = np.linalg.svd((field.reference-self.origin).T@(np.asarray(embedding)[self.indices]-self.destination))
        sign = np.eye(3)
        sign[-1, -1] = np.linalg.det(u@vt)
        self.rotation = u@sign@vt
        if np.max(abs((field.reference-self.origin)@self.rotation+self.destination-np.asarray(embedding)[self.indices])) > 2e-6:
            raise ValueError('fitted fragment embedding changed the source geometry')
        self.transform = np.zeros((field.reference.size, np.size(embedding)))
        for i, j in enumerate(self.indices):
            self.transform[3*i:3*i+3, 3*j:3*j+3] = self.rotation

    def __call__(self, xyz):
        from matrix_architect.model import ArchitectEvaluation
        x = (xyz[self.indices]-self.destination)@self.rotation.T+self.origin
        p = self.field(x)
        return ArchitectEvaluation(p.energy_hartree, self.transform.T@p.gradient_hartree_per_bohr,
            self.transform.T@p.hessian_hartree_per_bohr2@self.transform, ('energy', 'gradient', 'hessian'))


class FragmentSum:
    def __init__(self, fields, atoms, shift):
        self.fields, self.atoms, self.shift = tuple(fields), tuple(atoms), float(shift)

    def __call__(self, xyz):
        from matrix_architect.model import ArchitectEvaluation
        points = [f(xyz) for f in self.fields]
        return ArchitectEvaluation(self.shift+sum(p.energy_hartree for p in points),
            sum(p.gradient_hartree_per_bohr for p in points),
            sum(p.hessian_hartree_per_bohr2 for p in points), ('energy', 'gradient', 'hessian'))


def build_surface(job, data, case):
    from matrix_architect.zaff_reactive import ZAFFBasinInterpolation, BasinWeightJet
    from matrix_architect.native_local_field import NativeLocalField
    from matrix_architect.native_exchange_partition import NativeFieldPartition
    from matrix_architect.irc_energy_completion import IRCEnergyCompletion
    from matrix_architect.eckart_invariant_field import EckartInvariantField, EckartInvariantProgress
    from matrix_smith.eckart_alignment import EckartAlignment
    from matrix_smith.eckart_chart import eckart_rigid_constraint_rows
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_smith.reaction_path import bond_change_analysis_definition
    from matrix_smith.definition_io import _symmetry_operations
    from matrix_core import read_sectioned_lines
    from fit_oh_ch4_local_native_partition import internal_progress

    cm = 219474.6313632
    source = data/'docs/reports/clary_applications_20261024/extended_polyatomic_campaign_20261025'/case
    output = data/'docs/reports/zaff3_reactive_kinetics_20261028'/case
    output.mkdir(parents=True, exist_ok=True)
    roles = ['reactant', 'TS', 'OH', 'CH3', 'H2O'] if case == 'OH_CH4' else ['reactant', 'TS', 'NH2', 'H2']
    fitted = {}
    for role in roles:
        report = json.loads((job/'output'/case/role/'qualification.json').read_text())
        if report['highest_certified_level'] != 'ZAFF3' or not report['derivative_reproduction_10_cm']:
            raise ValueError('certified stationary ZAFF3 field required: '+case+'/'+role)
        fitted[role] = load_fit(job, data, case, role)[0]
    ts, _, raw, _, _ = load_fit(job, data, case, 'TS')
    reference = json.loads((source/'references.json').read_text())
    rx = np.asarray(reference['reactant_embedded_xyz_A'])
    atoms, mass = ts.atoms, np.load(job/'output'/case/'TS'/'ZAFF_refit_coefficients.npz')['masses']
    e0 = reference['reactant_energy_kcal']/627.5094740631
    barrier = reference['classical_forward_barrier_kcal']/627.5094740631
    if case == 'OH_CH4':
        product = json.loads((data/'docs/reports/oh_ch4_valence_calibration_20261026/product_geometry_checkpoint.json').read_text())
        px = np.asarray(product['xyz_angstrom'])
        ep = product['product_energy_kcal']/627.5094740631
        reactant_parts = [('reactant', [0, 1, 2, 3, 4]), ('OH', [5, 6])]
        product_parts = [('CH3', [1, 2, 3, 4]), ('H2O', [0, 5, 6])]
    else:
        product = json.loads((source/'product_references.json').read_text())
        px = np.asarray(product['product_embedding_xyz_A'])
        ep = e0+product['electronic_product_limit_cm']/cm
        reactant_parts = [('reactant', [0, 1, 2, 3])]
        product_parts = [(role, np.load(source/(role+'_product_field.npz'))['source_atom_indices']) for role in ('NH2', 'H2')]
    reactant = FragmentSum([EmbeddedFragment(fitted[r], ids, rx) for r, ids in reactant_parts], atoms, e0)
    products = FragmentSum([EmbeddedFragment(fitted[r], ids, px) for r, ids in product_parts], atoms, ep)
    shifted_ts = FragmentSum([lambda x: ts(x)], atoms, e0+barrier)
    # Expose the local quartic-bearing parent to the shared response fitter.
    shifted_ts.kernel, shifted_ts.quartic_model = ts.kernel, ts.quartic_model
    fields, geometries, arcs = [], [], []
    anchor_root = data/('docs/reports/oh_ch4_valence_calibration_20261026/local_native_partition_smith'
                       if case == 'OH_CH4' else 'docs/reports/nh3_native_scalar_qualification_20261026')
    raw_points = json.loads((source/'path.json').read_text())
    rows = sorted(raw_points['points']+raw_points['rejected_fields'], key=lambda r: r['arc_A_sqrt_amu'])
    for arc in (-.5, -.15, -.05, 0., .15, .5):
        if arc == 0.:
            field, xyz = shifted_ts, raw['xyz']
        else:
            anchor = anchor_root/f'cartesian_anchor_{arc:+.2f}.npz'
            if not anchor.exists():
                raise ValueError('missing existing Hessian checkpoint; no automatic reacquisition: '+str(anchor))
            packet = dict(np.load(anchor))
            xyz = packet['xyz']
            local_raw = dict(raw, xyz=xyz)
            folder = output/f'anchor_{arc:+.2f}'
            folder.mkdir(exist_ok=True)
            geometry, kernel = stationary_geometry(local_raw, source/'TS.xyzin', np.array(atoms), mass,
                folder, transition_state=True)
            # A nonstationary E/G/H observation constrains a local native
            # quadratic jet, not an independently parameterized physical
            # ZAFF0 potential or unmeasured anharmonic coefficients.
            field = NativeLocalField.from_cartesian_jet(atoms, kernel, xyz,
                float(packet['energy']), packet['gradient'], packet['hessian'],
                rigid_constraint_rows=eckart_rigid_constraint_rows(xyz, mass))
            save(folder/'source_identity.json', dict(path=str(anchor), sha256=digest(anchor),
                nonstationary_path_jet=True, stationary_ZAFF_promotion_claimed=False,
                closure='measured local quadratic jet in native internal coordinates'))
        fields.append(ParentAdapter(EckartInvariantField(field, xyz, mass)))
        geometries.append(xyz)
        arcs.append(arc)
    fields = [ParentAdapter(EckartInvariantField(reactant, rx, mass)), *fields,
              ParentAdapter(EckartInvariantField(products, px, mass))]
    geometries = [rx, *geometries, px]
    alignment = EckartAlignment(raw['xyz'], mass)
    aligned = json.loads(json.dumps(raw_points))
    roots = np.repeat(np.sqrt(mass), 3)
    for row in aligned['points']+aligned['rejected_fields']:
        x, a, _ = alignment.differential(np.asarray(row['xyz_A']))
        row['xyz_A'] = x.tolist()
        row['tangent'] = (roots*(a@(np.asarray(row['tangent'])/roots))).tolist()
    definition = read_gic_definition_from_xyzin(source/'TS.xyzin')
    definition = bond_change_analysis_definition(definition, atom_symbols=atoms,
        symmetry_operations=_symmetry_operations(read_sectioned_lines(source/'TS.xyzin')))
    base_progress = internal_progress(definition, aligned, [alignment.value(x) for x in geometries],
        masses=mass, project_rigid=True)
    progress = EckartInvariantProgress(base_progress, raw['xyz'], mass)
    positions = np.array([progress.value(x) for x in geometries])
    selector = NativeFieldPartition(fields, positions, progress)
    weight_cache = {}
    def weight_jet(x):
        key = np.asarray(x).tobytes()
        if weight_cache.get('key') == key:
            return weight_cache['jet']
        p = progress(x)
        w, first, second = selector.weights(p.value)
        jet = BasinWeightJet(w, first[:, None]*p.gradient_per_bohr,
            first[:, None, None]*p.hessian_per_bohr2+second[:, None, None]*np.outer(p.gradient_per_bohr, p.gradient_per_bohr))
        weight_cache.update(key=key, jet=jet)
        return jet
    scalar = ZAFFBasinInterpolation([ActiveParent(f, i, weight_jet) for i, f in enumerate(fields)],
                                  weight_jet, atoms=atoms)
    scalar.positions = positions
    positions_e, residual = [positions[0]], [0.]
    retained = []
    for row in rows:
        x = np.asarray(row['xyz_A'])
        s = progress.value(x)
        if not positions[0] < s < positions[-1]:
            continue
        positions_e.append(s)
        residual.append(e0+row['electronic_cm']/cm-scalar(x).energy_hartree)
        retained.append(row)
    positions_e.append(positions[-1])
    residual.append(0.)
    protected = {float(x): 4 if arc == 0. else 2 for x, arc in zip(positions[1:-1], arcs)}
    model = IRCEnergyCompletion(scalar, progress, positions_e, residual, protected_orders=protected)
    audit = []
    for row in retained:
        x = np.asarray(row['xyz_A'])
        audit.append(dict(arc=row['arc_A_sqrt_amu'], energy_error_cm=(model(x).energy_hartree-e0)*cm-row['electronic_cm']))
    save(output/'surface_assembly.json', dict(case=case, construction=scalar.schema,
        hierarchy='ZAFF0--ZAFF3 certified stationary parents; ZAFF4 not claimed',
        old_fitted_potential_used=False, source_Hessian_centers=5, new_QM_points=0, new_source_points=0,
        source_IRC_energies=audit, physical_stationary_roles=roles,
        shared_observed_stationary_quartics_and_LAM_spectra=True,
        stationary_fields={r: digest(job/'output'/case/r/'ZAFF_refit_coefficients.npz') for r in roles}))
    owner = SimpleNamespace(MASS=mass, TS_LAM_count=int(case == 'OH_CH4'), FOLDER=anchor_root)
    return model, raw, retained, e0, owner, rx, output


if __name__ == '__main__':
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('verified Oracle host required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--shared-code', type=Path, required=True)
    parser.add_argument('--case', choices=['OH_CH4', 'H_NH3'], required=True)
    args = parser.parse_args()
    configure(args.job, args.data, args.shared_code)
    sys.path.insert(0, str(args.job/'kinetic_code/benchmarks/clary_tunneling'))
    result = build_surface(args.job, args.data, args.case)
    print('REACTIVE_SURFACE_ASSEMBLED', args.case, len(result[2]), str(result[-1]), flush=True)
