"""Validate the effective parent of a native internal-coordinate PES.

A Cartesian harmonic anchor reproduces only a reference two-jet. It is not
an invariant, compiled molecular potential away from that reference.
"""


def validate_native_parent_contract(record):
    """Reject an implicit Cartesian fallback before a PES can be evaluated.

    Serialized outer fields may retain diagnostic metadata. Only the parent
    actually selected by the runtime is checked. Physical nonbonded/native
    parents and explicitly compiled seed potentials remain valid paths.
    File-backed parents are checked when their verified artifact is loaded.
    """
    nested = record.get('frozen_parent_artifact')
    if nested is not None:
        validate_native_parent_contract(nested)
        return
    if record.get('frozen_parent_candidate'):
        return
    field = record.get('canonical_field')
    if field is not None and field.get('metadata', {}).get('diagonal_seed_model') is None:
        raise ValueError(
            'A Cartesian harmonic anchor is not a displaced native ZAFF2 PES '
            'parent. Compile the physical internal-coordinate reference parent '
            'with the existing canonical nonbonded/native response builder; '
            'do not use the harmonic fallback outside the reference geometry.'
        )
