"""Reuse a saved electronic reference without changing its symmetry sector.

This is backend projection and state bookkeeping, not chemical perception.
The calling acquisition provides the checkpoint and its content fingerprint.
No electronic optimization is performed by this module.
"""
from pathlib import Path
import hashlib
import numpy as np


def retain_response_orbitals(path,*,source_sha256,coefficients=None,
        orbital_energies=None,occupations=None,symmetry_labels=None,
        context_signature='',allow_legacy=False):
    """Persist the exact orbital frame used by saved response amplitudes.

    Degenerate orbitals may rotate or change sign when reconstructed with a
    different numerical backend. Restore these actual coefficients rather than
    attaching an old response vector to a newly reconstructed orbital frame.
    Legacy frames require explicit qualification by the calling solver, which
    must check their response residual before reusing or upgrading amplitudes.
    """
    import tempfile
    path=Path(path)
    if (not isinstance(source_sha256,str) or len(source_sha256)!=64
            or any(v not in '0123456789abcdef' for v in source_sha256)
            or not isinstance(context_signature,str)):
        raise ValueError('Supply the electronic source SHA256 and context signature')
    stored_signature=None;legacy=False
    if path.exists():
        with np.load(path,allow_pickle=False) as data:
            source=str(data['source_sha256'] if 'source_sha256' in data else data['fchk_sha256'])
            if source!=source_sha256 or str(data.get('context_signature',''))!=context_signature:
                raise ValueError('Retained orbitals belong to a different electronic reference')
            coefficients=data['coefficients'];orbital_energies=data['energies']
            occupations=data['occupations'];symmetry_labels=data['irreps']
            stored_signature=str(data['reference_sha256']) if 'reference_sha256' in data else None
        legacy=stored_signature is None
        if legacy and not allow_legacy:
            raise ValueError('Legacy orbital frame requires explicit response qualification')
    c=np.asarray(coefficients);e=np.asarray(orbital_energies);o=np.asarray(occupations)
    if c.ndim!=2 or e.ndim!=1:
        raise ValueError('Supply retained coefficients and orbital energies')
    labels=np.zeros(len(e),dtype=np.int64) if symmetry_labels is None else np.asarray(symmetry_labels)
    if (c.ndim!=2 or e.ndim!=1 or c.shape[1]!=len(e) or o.shape!=e.shape
            or labels.shape!=e.shape or labels.dtype.kind not in 'iu'
            or any(np.iscomplexobj(v) for v in (c,e,o))
            or not all(np.isfinite(v).all() for v in (c,e,o))
            or np.any(o<0) or np.any(o>2)):
        raise ValueError('Invalid retained coefficients, energies, occupations or symmetry labels')
    signature=hashlib.sha256(c.tobytes()+e.tobytes()+o.tobytes()+labels.tobytes()
                            +source_sha256.encode()+context_signature.encode()).hexdigest()
    if stored_signature is not None and stored_signature!=signature:
        raise ValueError('Retained orbital coefficients or metadata have changed')
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as handle:
            temporary=Path(handle.name)
            np.savez(handle,coefficients=c,energies=e,occupations=o,irreps=labels,
                source_sha256=source_sha256,fchk_sha256=source_sha256,
                context_signature=context_signature,reference_sha256=signature)
        try:temporary.replace(path)
        finally:
            if temporary.exists():temporary.unlink()
    return dict(coefficients=c,energies=e,occupations=o,irreps=labels,
                reference_sha256=signature,legacy_requires_qualification=legacy)


def project_checkpoint_reference(mol, checkpoint, *, expected_sha256):
    from pyscf import scf
    from pyscf.scf import hf_symm, uhf_symm

    path = Path(checkpoint)
    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_hash != expected_sha256:
        raise ValueError('electronic reference checkpoint fingerprint differs from the declared input')
    source, record = scf.chkfile.load_scf(str(path))
    if (source.natm != mol.natm or source.charge != mol.charge or source.spin != mol.spin
            or not np.array_equal(source.atom_charges(), mol.atom_charges())
            or not np.allclose(source.atom_coords(), mol.atom_coords(), atol=1.e-9, rtol=0)):
        raise ValueError('common-state reference requires identical atoms, geometry, charge and spin')
    if source.groupname != mol.groupname:
        raise ValueError('reference and target symmetry groups require an explicit state mapping')
    coefficients = np.asarray(record['mo_coeff'], float)
    occupations = np.asarray(record['mo_occ'], float)
    if coefficients.ndim == 3:
        density = np.einsum('spi,si,sqi->spq', coefficients, occupations, coefficients)
        counts = (uhf_symm.get_irrep_nelec(source, coefficients, occupations)
                  if source.groupname != 'C1' else {})
    elif coefficients.ndim == 2:
        if source.spin:
            density = np.array([(coefficients*np.minimum(occupations, 1.))@coefficients.T,
                (coefficients*np.maximum(occupations-1., 0.))@coefficients.T])
            counts = {}
            if source.groupname != 'C1':
                labels = hf_symm.get_orbsym(source, coefficients)
                counts = {name: (int(np.sum(np.minimum(occupations[labels == irrep], 1.))),
                                 int(np.sum(np.maximum(occupations[labels == irrep]-1., 0.))))
                          for name, irrep in zip(source.irrep_name, source.irrep_id)}
        else:
            density = (coefficients*occupations)@coefficients.T
            counts = (hf_symm.get_irrep_nelec(source, coefficients, occupations)
                      if source.groupname != 'C1' else {})
    else:
        raise ValueError('unsupported saved reference orbital representation')
    if mol.spin and any(alpha < beta for alpha, beta in counts.values()):
        raise ValueError('source irrep spin populations cannot be represented by this restricted reference')
    # Use the resident backend cross-basis projector, including the UHF spin
    # densities when the target is a restricted open-shell calculation.
    projected = scf.addons.project_dm_nr2nr(source, density, mol)
    return projected, counts, dict(checkpoint=str(path.resolve()), sha256=actual_hash,
        source_basis=str(source.basis), target_basis=str(mol.basis),
        symmetry_group=mol.groupname,
        irrep_electrons={key: list(map(int, value)) if isinstance(value, tuple) else int(value)
                        for key, value in counts.items()},
        convention='same geometry and spin; projected density and retained irrep electron counts')
