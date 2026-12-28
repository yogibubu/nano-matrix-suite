# SATI tensor thermal optical response

The SATI vibronic owner is `matrix_trinity.thermal_tensor_response`.
The Python namespace is retained for package compatibility; this solver belongs
to SATI, not the TRINITY vibrational program. KeyMaker exposes the approved
`sati-coupled-thermal-vibronic.v9` pilot through `--coupled-thermal-vibronic`.
The existing optional `matrix-trinity[tensor]` dependency pins quimb 1.15.0.

This owner represents the supplied Hamiltonian and FC/HT operator without
changing the physical fields, electronic origins, temperature or linewidth.
It retains both DVR sectors, all mixed coordinate and momentum operators,
and the complete optical source. Projected q^2 and p^2 include the exterior
ladder contribution before local basis truncation. No coefficient-pruning
threshold is introduced.

`exact_product_sum_mpo` performs a bipartite vertex-cover factorization of
coefficient strings. Its zero truncation certificate describes algebraic rank
truncation, not floating-point roundoff. Unlike a global Frobenius certificate,
it does not amplify identity-site normalization along a long oscillator chain.
Independent dense/product-state tests check the numerical construction.
The historical compressed-product API and its default remain unchanged.

Large MPO actions are contracted one site at a time. Weighted right-SVD errors
use the source's isometric prefixes and spectral bounds for the operator
prefixes. Their triangle sum bounds discarded vector norm without allocating
the entire enlarged product state. Small actions retain the previous route.
When even one local product/SVD exceeds the bounded workspace, a row-block
contraction builds a candidate right subspace. Numerical probes have a fixed
seed and are unrelated to molecular sampling. Acceptance is deterministic:
every matrix entry is revisited, and the complete Frobenius residual of the
actual returned subspace is measured directly. Its original prefix-weighted
bound must pass the same allocated vector-error threshold. A deficient
subspace is enlarged or fails explicitly; no tolerance is increased.
The returned right subspace is orthonormalized before the residual check.
If the requested bound is below projection roundoff, a complete identity
right factor can retain every column with exactly zero discarded component,
provided it fits the same workspace. This is recorded separately from a
measured-residual certificate. It never accepts a residual above tolerance.
Only bounded row blocks and the retained subspace are stored. No full product
state, full local product matrix or full SVD workspace is required. The source,
operator, packet and declared memory limits are preserved.
Canonical state rounding uses the orthogonality of successive discarded
subspaces to accumulate squared errors. Neither routine rescales singular
values or normalizes a propagated packet.

The optical carrier is removed before the Hamiltonian action and restored in
the Fourier energy axis. Short-iterative Lanczos dense output is checkpointed
between time blocks. The unit-vector truncation budget is applied after
normalizing a new Krylov direction and is recorded separately from dimensionful
H-action error. Independent tests cover both full reorthogonalization and the
three-vector recurrence, exact dense propagation, line shapes and restart.

Local dimensions, tensor error, matrix-function convergence, Fourier aliasing
and time-window convergence are distinct checks. A single modal calculation
returns `TENSOR_BASIS_REFINEMENT_REQUIRED`, never a final molecular qualification.
The current v9 qualification stage accepts separable initial harmonic/DVR
Gibbs states only. Nonzero initial DVR/bath cross terms are rejected explicitly;
full correlated initial Gibbs preparation requires its separate qualified
extension before the molecular DVR calculations can use this path.

All original weighted-space molecular calculations and numerical failures
remain archived. Passing algebraic tests does not establish convergence of a
molecular spectrum, and no diagnostic trace is relabelled as a final result.

For exactly uncoupled electronic operators, the optional
`split_uncoupled_electronic_blocks` factorizes their invariant direct sum.
Every off-diagonal constant, linear and mixed DVR operator must be exactly
zero; a nonzero value, however small, rejects this route. The common initial
state and all FC/HT sources are retained for each block, and their absorption
measures are summed. `electronic_block_workers` controls independent block
workers; the declared total workspace is divided between them. Coupled models
always retain their complete electronic operator. An independent dense
spectral test checks both the coupled route and the parallel uncoupled sum.


Quadratic residuals are compressed through their symmetric coefficient
matrices. Each discarded residual A has the finite-space operator bound
||A||_2 sum_i ||q_i||_2^2 / 2 (and the corresponding momentum bound).
Electronic diagonal-block errors combine by a maximum. Retained collective
squares carry their exterior-ladder correction explicitly. This uses the
existing operator-error budget and preserves all nonquadratic terms exactly;
it is a norm-certified representation of the supplied Hamiltonian.

The Gaussian-filtered time tail can be bounded independently of a wavepacket:
window_width / (sigma sqrt(2 pi)) erfc(sigma a T / sqrt(2)), with
 a = phase_per_cm_per_fs. The bound follows from unitary Cauchy–Schwarz and is
normalized by the complete optical source strength. Values after that bound
passes its allocated budget are padded by zero on the unchanged Fourier grid.
The bound is added to the remaining numerical checks and never qualifies the
modal basis. This avoids propagating a spectrally negligible tail; it does not
alter the linewidth, temperature or Hamiltonian.

Global trial-direction recompression uses only the unused certified direction
budget. If the streamed action discards at most e1 and the trial-operator bound
is eo, canonical whole-image rounding may spend at most E-eo-e1. The recorded
triangle bound eo+e1+e2 remains no larger than the original E. This rounding
acts only on H|psi>, before constructing the joint trial basis; |psi> itself
is unchanged. Canonical recompression can remove suffix directions retained
by conservative prefix bounds. If it does not fit the original workspace,
the previous certified image is retained with an explicit record. Packet
rounding, local exponentials, the Hamiltonian and all final spectral gates
retain their existing tolerances.

## Source-exact execution on another host

KeyMaker also registers `sati-portable-thermal-quadrature.v1`, owned by
`matrix_trinity.portable_thermal_quadrature`. The existing
`--coupled-thermal-vibronic` entry point accepts
`matrix.sati.portable_thermal_task.v1`, with action `export` or `run`.
This route distributes the established weighted-space channel quadratures;
it is independent of tensor compression and changes no spectral control.

Export requires a budget in the original plan and the already qualified
Gibbs checkpoint. It stores the complete floating-point Hamiltonian factors,
including physical/auxiliary mixed DVR operators, and all signed FC/HT source
columns. Existing source-bound recurrence identities and checkpoint artifacts
are checked before export. Import verifies the manifest, numerical archive,
original request and complete recurrence identity. It does not recompute the
small reference eigendecomposition, thermal packet or optical source on the
receiving architecture. This avoids rejecting a valid restart because a
platform's reconstructed eigenvectors differ by floating-point roundoff;
the identity check itself is never weakened.

The run action specifies the manifest path, its SHA-256 and the independent
optical channels. `--coupled-thermal-checkpoints` points to a private recurrence
directory. A verified existing recurrence resumes at its saved step; completed
channels are reused without a Hamiltonian action. Finished channels can be
returned through `thermal_checkpoint.publish_completed_channel` during a
single-writer handoff. Original checkpoints remain intact. The result remains
`partial_optical_channels_only`; all original coefficient-basis, thermal and
full-spectrum tests are still required. Lossless transport compression is an
I/O choice and leaves every exported numerical array unchanged.
