"""Reuse mode irreps saved in TRINITY's reference job and SMITH's tables.

This historical field archive does not embed its mode irreps. The existing
matrix_gaussian parser reads the assignments from its accompanying reference;
printed frequencies only check ordering, never supply numerical force constants.
"""
import hashlib
from pathlib import Path
import numpy as np
from matrix_gaussian import read_gaussian_log_normal_modes
from matrix_pdvci.symmetry import ProductSymmetry


def symmetry(data, cap):
    source=Path(__file__).resolve().parents[2]/'trinity_esalci_h2co_gdv/reference_gaussian_h2co.log'
    saved=read_gaussian_log_normal_modes(source)
    if len(saved.irreps)!=len(data['frequencies_cm']):
        raise ValueError('saved symmetry assignment does not match the field mode count')
    if np.max(abs(saved.frequencies_cm-data['frequencies_cm']))>.02:
        raise ValueError('saved reference and acquired field mode ordering differ')
    sym=ProductSymmetry.from_smith_irreps(point_group='C2v',
        operation_labels=('E','C2z','sigma_xz','sigma_yz'),
        mode_irreps=saved.irreps,modal_dimensions=(cap+1,)*len(saved.irreps),
        property_irreps=('B1','B2','A1'),
        hamiltonian_tolerance_cm=.01,property_tolerance=1e-7)
    provenance=dict(source=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        parser='matrix_gaussian.read_gaussian_log_normal_modes',
        character_table='matrix_smith.symmetry_labels.irrep_characters_for_operations',
        mode_irreps=saved.irreps,property_irreps=('B1','B2','A1'),
        assignment='saved reference mode order; no geometry symmetry recalculation')
    return sym,saved.irreps,provenance
