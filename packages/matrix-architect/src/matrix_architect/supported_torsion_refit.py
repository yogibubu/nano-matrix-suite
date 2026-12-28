"""Linear responses of existing, radially supported ZAFF torsion terms.

No chemical perception is performed here. Atom types, torsion paths, phases,
and dissociation supports are consumed from the compiled ORACLE-backed field.
"""
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np

from matrix_chem import Primitive, eval_primitives, primitive_b_matrix
from matrix_zaff.bonded import BondOrderDampedTorsionPotential, UFFFourierTerm
from matrix_zaff.seed_runtime import _bond_support_from_record

BOHR = .529177210903


def refit_relaxed_reference_centers(model, coordinates_angstrom, target_gradient, *, source):
    """Compensate existing bare bond/angle centers on a restrained reference.

    Uses ARCHITECT's existing chemical grouping, parameter bounds, and total
    field evaluator. Only the dihedral-preserving gradient is fitted. This
    supplies no QM Hessian and does not promote a transferable ZAFF0 library.
    """
    from .seed_compiler import _refit_periodic_reference_stationarity

    projector = relaxed_gradient_projection(model, coordinates_angstrom)
    return _refit_periodic_reference_stationarity(model, coordinates_angstrom,
        source=source, target_gradient_hartree_per_bohr=target_gradient,
        gradient_projector=projector,
        group_by_chemical_class=False,
        fit_target='QM_CONSTRAINED_REFERENCE_GRADIENT_IN_RELAXED_SUBSPACE')


@dataclass(frozen=True)
class SupportedTorsionResponse:
    labels: tuple[str, ...]
    # (record index, term index, normalized amplitude, phase shift)
    columns: tuple[tuple[tuple[int, int, float, float], ...], ...]

    def evaluate(self, model, coordinates_angstrom):
        xyz = np.asarray(coordinates_angstrom, dtype=float)
        energies = np.zeros(len(self.columns))
        gradients = np.zeros((xyz.size, len(self.columns)))
        cached = {}
        for j, column in enumerate(self.columns):
            for record_index, term_index, amplitude, shift in column:
                record = model['torsions'][record_index]
                if record_index not in cached:
                    a, b, c, d = record['atoms']
                    primitives = (Primitive('bond', (a, b)), Primitive('bond', (b, c)),
                                  Primitive('bond', (c, d)), Primitive('dihedral', (a, b, c, d)))
                    cached[record_index] = (eval_primitives(primitives, xyz),
                        primitive_b_matrix(primitives, xyz),
                        tuple(_bond_support_from_record(r) for r in record['radial_factors']))
                values, jacobian, supports = cached[record_index]
                term = record['terms'][term_index]
                potential = BondOrderDampedTorsionPotential(*supports, (
                    UFFFourierTerm(amplitude, int(term['periodicity']),
                                   float(term['phase_radian'])+shift),))
                value = potential.derivatives(*values)
                energies[j] += value.energy
                gradients[:, j] += jacobian.T @ value.gradient * BOHR
        return energies, gradients

    def apply(self, model, coefficients_hartree):
        """Add the response exactly using the existing supported term format."""
        coefficients = np.asarray(coefficients_hartree, dtype=float)
        if coefficients.shape != (len(self.columns),) or not np.all(np.isfinite(coefficients)):
            raise ValueError('one finite coefficient required for each supported response')
        result = deepcopy(model)
        for coefficient, column in zip(coefficients, self.columns, strict=True):
            for ri, ti, amplitude, shift in column:
                original = model['torsions'][ri]['terms'][ti]
                result['torsions'][ri]['terms'].append(dict(original,
                    amplitude_hartree=float(coefficient*amplitude),
                    phase_radian=float(original['phase_radian'])+shift,
                    source='SUPPORTED_TORSION_RESIDUAL_REFIT'))
        return result


def supported_torsion_response(model, central_bonds, *, group_by_types=True):
    """Tie existing terms by central bond, harmonic, and optional terminal types.

    Each column preserves the relative signed amplitudes and chemical phases
    of the compiled paths. Cosine and phase-quadrature responses permit an
    amplitude/phase refit, including cancellation of the old prior. Tiny pi
    priors are normalized before fitting; no enormous scale factor is solved.
    """
    bonds = {tuple(sorted(map(int, bond))) for bond in central_bonds}
    grouped = {}
    for ri, record in enumerate(model['torsions']):
        bond = tuple(sorted(record['atoms'][1:3]))
        if bond not in bonds:
            continue
        if record.get('torsion_chemical_rule', {}).get('owner') != 'ORACLE':
            raise ValueError('supported refitting requires frozen ORACLE torsion rules')
        types = tuple(model['atom_types'][i] for i in record['atoms'])
        types = min(types, types[::-1]) if group_by_types else ()
        for ti, term in enumerate(record['terms']):
            amplitude = float(term['amplitude_hartree'])
            if amplitude:
                key = (bond, int(term['periodicity']), types)
                grouped.setdefault(key, []).append((ri, ti, amplitude))
    columns, labels = [], []
    for key, terms in sorted(grouped.items()):
        norm = math.hypot(*(amplitude for _, _, amplitude in terms))
        for channel, shift in (('in_phase', 0.), ('quadrature', math.pi/2)):
            columns.append(tuple((ri, ti, amplitude/norm, shift) for ri, ti, amplitude in terms))
            labels.append(f'{key}:{channel}')
    if not columns:
        raise ValueError('no nonzero compiled terms cover the requested central bonds')
    return SupportedTorsionResponse(tuple(labels), tuple(columns))


def relaxed_gradient_projection(model, coordinates_angstrom):
    """Project onto motions that preserve every supplied proper dihedral.

    Uses the owner's analytic primitive B rows. SVD removes redundant rows;
    no new ring, bond, symmetry, or torsion assignment is inferred.
    """
    xyz = np.asarray(coordinates_angstrom, dtype=float)
    primitives = tuple(Primitive('dihedral', tuple(r['atoms'])) for r in model['torsions'])
    if not primitives:
        return np.eye(xyz.size)
    b = primitive_b_matrix(primitives, xyz)
    _, singular, vh = np.linalg.svd(b, full_matrices=False)
    rank = int(np.count_nonzero(singular > singular[0]*1.e-10))
    return np.eye(xyz.size) - vh[:rank].T @ vh[:rank]


def install_supported_torsion_pair_fit(model, quads, selection):
    """Restore a selected analytic fit in the ordinary supported ZAFF format."""
    result=deepcopy(model);axes=selection['selected']['axes'];pair=selection['selected']['pair']
    origin=selection['reference_phases_radian'];coeff=np.asarray(selection['coefficients_hartree'])
    if len(quads)!=2 or len(coeff)!=1+2*sum(map(len,axes))+(4 if pair is not None else 0):
        raise ValueError('torsion fit coefficient/support mismatch')
    if abs(coeff[0])>1.e-9:raise ValueError('reference-anchored fit must have zero energy offset')
    supports={};cursor=1
    for axis,quad in enumerate(quads):
        record=next((r for r in result['torsions'] if tuple(r['atoms']) in (tuple(quad),tuple(quad)[::-1])),None)
        if record is None or record.get('torsion_chemical_rule',{}).get('owner')!='ORACLE':
            raise ValueError('fit requires an existing ORACLE torsion path')
        atoms=record['atoms']
        for bond,factor in zip(zip(atoms[:-1],atoms[1:]),record['radial_factors'],strict=True):
            key=tuple(sorted(bond))
            if key in supports and supports[key]!=factor:raise ValueError('inconsistent shared bond support')
            supports[key]=deepcopy(factor)
        for n in axes[axis]:
            cosine,sine=coeff[cursor:cursor+2];cursor+=2
            # A(cos-1) is one signed (1+cos) term; sin is an opposite pair.
            terms=((-cosine,n*origin[axis]+math.pi),
                   (sine/2,n*origin[axis]+math.pi/2),
                   (-sine/2,n*origin[axis]-math.pi/2))
            record['terms'].extend(dict(amplitude_hartree=float(a),periodicity=int(n),
                phase_radian=float(phase),source='REFERENCE_ANCHORED_TORSION_REFIT')
                for a,phase in terms if a!=0.)
    if pair is not None:
        for kinds in ((a,b) for a in ('cos','sin') for b in ('cos','sin')):
            amplitude=coeff[cursor];cursor+=1
            if amplitude==0.:continue
            result.setdefault('torsion_pairs',[]).append(dict(
                schema='matrix.zaff.supported_torsion_pair.v1',
                left_atoms=list(quads[0]),right_atoms=list(quads[1]),
                bond_atoms=[list(b) for b in supports],radial_factors=list(supports.values()),
                periodicities=list(pair),reference_phases_radian=list(origin),kinds=list(kinds),
                amplitude_hartree=float(amplitude),source='REFERENCE_ANCHORED_TORSION_REFIT'))
    return result
