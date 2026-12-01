# Symmetry-preserving transport of vibrational fields

A Cartesian high-level Hessian and a low-level anharmonic field can describe
the same molecular symmetry with slightly different numerical frames.
Dense diagonalization then mixes nominally forbidden sectors by roundoff and
turns exact tensor zeros into many small coefficients. Dropping coefficients
by magnitude would also remove genuine weak interactions.

## General finite-group construction

The input is the complete real action A(g) on native coordinates. Metric
whitening gives the orthogonal action

    O(g) = G0^(-1/2) A(g) G0^(1/2).

`field_symmetry.canonical_actions` checks orthogonality, identity and closure.
Representations close to signed permutations are repaired only within the
declared representation precision and only if the resulting full operation
set remains closed. Nonfaithful representations require uniform image
multiplicities. General dense representations are retained.

For a rank-r modal tensor the Reynolds projector is

    P_r = (1/|G|) sum_g O(g) tensor_product ... tensor_product O(g).

This is an orthogonal projector for any real finite group, including
nonabelian groups. For the multi-index I, its diagonal is cheaply obtained as

    (P_r)[I,I] = (1/|G|) sum_g product_k O(g)[i_k,i_k].

Since (P_r)[I,I] = ||P_r e_I||^2, a zero diagonal identifies an entirely
forbidden row. `invariant_tensor` projects the tensor and enforces only these
structural zeros, recognized at machine precision. There is no force-constant
amplitude cutoff. A symmetry-allowed coefficient of 1e-30 is retained in the
regression test.

The quadratic field is projected first. Its structural blocks are
independently diagonalized, keeping the cross-block entries of the mode
transformation exactly zero. The rank-three and rank-four potential and
kinetic tensors are transformed consistently and projected in the modal
representation. Orthogonal modal transformations apply equally to q and p.
The existing contraction code consequently sees the sparse invariant
operator rather than a dense collection of forbidden numerical residues.

## Automatic acquisition

The dual-level builder obtains operations from the existing ORACLE molecular
symmetry implementation. The group is not declared by the molecule input.
Only operations shared by the two aligned geometries and isotope masses
are retained. A high-level Hessian violating a shared operation beyond the
declared acquisition tolerance is rejected rather than forcibly averaged.
Raw coordinate actions, numerical repair precision and source diagnostics
are recorded in the field provenance. `SonicVPT2Input.symmetry_actions` and
`symmetry_tolerance` carry the native action into production modalization.
Requests without symmetry metadata retain their previous modalization.

Tests cover C3v's nonabelian real E representation, projector invariance and
idempotency, covariance under a change of basis, invalid operation sets,
structural blocks and preservation of tiny allowed coefficients.

## Naphthalene transport check

ORACLE detects D2h with eight operations. The repaired action differs from
the acquired mode action by less than 3e-8. The composite harmonic frequencies
change by at most 6.1e-11 cm^-1. Ground-state cubic connections drop from
19,648 to 2,654; nonzero modal cubic entries drop from 110,592 to 14,556.
The anharmonic source tensors remain the original B3LYP field in its native
chart. The group projector acts during their modal transport.
