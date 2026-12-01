"""Real one-dimensional symmetry characters for contracted product functions."""
from dataclasses import dataclass
import numpy as np
from .effective import _dense


@dataclass(frozen=True)
class ProductSymmetry:
    """Characters under commuting order-two generators, per mode and modal level.

    Works for real Abelian irreps, including parity-adapted DVR functions.
    A multidimensional non-Abelian irrep requires an explicitly symmetry-adapted
    configuration basis; assigning scalar characters to its components is invalid.
    Property components have their own characters and may connect distinct blocks.
    """
    modal_characters: tuple
    property_characters: tuple = ()
    hamiltonian_tolerance_cm: float = 1e-8
    property_tolerance: float = 1e-10

    @classmethod
    def from_smith_irreps(cls, *, point_group, operation_labels, mode_irreps,
                         modal_dimensions, property_irreps=(), operation_matrices=None,
                         **tolerances):
        """Consume saved mode assignments using SMITH's character tables.

        No molecular symmetry detection or mode reassignment is performed.
        For general DVR modals, use their saved per-level characters directly.
        """
        from matrix_smith.symmetry_labels import irrep_characters_for_operations
        table = dict(irrep_characters_for_operations(operation_labels, point_group,
                                                       operation_matrices))
        if len(mode_irreps) != len(modal_dimensions):
            raise ValueError('one saved irrep and dimension are required per mode')
        used = tuple(mode_irreps) + tuple(property_irreps)
        for irrep in used:
            if irrep not in table or not np.all(np.isin(table[irrep], (-1, 1))):
                raise ValueError('saved irreps must have real one-dimensional characters')
        modal = tuple(tuple(tuple(int(c)**level for c in table[irrep]) for level in range(size))
                      for irrep, size in zip(mode_irreps, modal_dimensions))
        props = tuple(tuple(int(c) for c in table[irrep]) for irrep in property_irreps)
        return cls(modal, props, **tolerances)

    def labels(self, states):
        tables = [np.asarray(table) for table in self.modal_characters]
        if not tables or any(t.ndim != 2 for t in tables):
            raise ValueError('modal characters require level x generator tables')
        count = tables[0].shape[1]
        if count == 0 or any(t.shape[1] != count or not np.all(np.isin(t,(-1,1))) for t in tables):
            raise ValueError('characters must be +/-1 for a common set of generators')
        if min(self.hamiltonian_tolerance_cm,self.property_tolerance) < 0:
            raise ValueError('symmetry tolerances must be nonnegative')
        result=[]
        for state in states:
            if len(state)!=len(tables) or any(n<0 or n>=len(t) for n,t in zip(state,tables)):
                raise ValueError('state outside modal character tables')
            result.append(tuple(int(c) for c in np.prod([t[n] for t,n in zip(tables,state)],axis=0)))
        return tuple(result)

    def project(self, matrix, labels, character=None, *, property_component=False):
        """Remove only explicitly allowed symmetry noise, rejecting larger leakage."""
        chars=np.asarray(labels,dtype=int)
        character=np.ones(chars.shape[1],dtype=int) if character is None else np.asarray(character)
        if character.shape!=(chars.shape[1],) or not np.all(np.isin(character,(-1,1))):
            raise ValueError('invalid property character')
        coo=matrix.tocoo(copy=True)
        allowed=np.all(chars[coo.row]*chars[coo.col]==character,axis=1)
        residual=float(np.max(abs(coo.data[~allowed]),initial=0))
        tolerance=self.property_tolerance if property_component else self.hamiltonian_tolerance_cm
        if residual>tolerance:
            raise ValueError(f'forbidden symmetry matrix element {residual:.6g} exceeds {tolerance:.6g}')
        coo.data[~allowed]=0
        out=coo.tocsr(); out.eliminate_zeros()
        return out,residual


def block_eigh(matrix, labels, *, roots=None):
    """Diagonalize sectors, optionally retaining only the lowest global roots.

    The default returns every eigenpair needed by external-space dressing.
    A finite complete-P reference can request just its target roots.
    """
    if roots is not None and (type(roots) is not int or roots < 1):
        raise ValueError("positive integer root count required")
    groups={}
    for i,label in enumerate(labels):
        groups.setdefault(tuple(label),[]).append(i)
    energies=[]; columns=[]; sectors=[]
    for label,indices in sorted(groups.items()):
        block=matrix[np.ix_(indices,indices)]
        if roots is None:
            e,u=np.linalg.eigh(_dense(block))
        else:
            # Reuse the existing PDVCI modal solver (ARPACK for sparse blocks).
            from .mcscf import _lowest_roots
            e,u=_lowest_roots(block,min(roots,len(indices)))
        embedded=np.zeros((len(labels),len(e)),dtype=u.dtype)
        embedded[indices]=u
        energies.extend(e); columns.append(embedded); sectors.extend([label]*len(e))
    order=np.argsort(energies,kind='stable')
    if roots is not None:
        order=order[:roots]
    return np.asarray(energies)[order],np.column_stack(columns)[:,order],tuple(sectors[i] for i in order)
