# Common translated oscillator basis for the unchanged thermal field

Owner: `matrix_trinity.thermal_tensor_response.run_tensor_thermal_workflow`.
Request/result schemas: `matrix.trinity.coupled_thermal_request.v15` and
`matrix.trinity.coupled_thermal_result.v15`.

This extends the previously authorized translated-basis pilot to the complete
DVR field after independent checks. It is a numerical representation, not a
new surface or excited-state geometry model. Retain the approved S0-relaxed
DVR path and the AS/AH planar fields, MC origins, couplings and optical data.

Set `tensor_basis.coordinate_translation` to
`common_initial_curvature_force_balance`. For each physical SAM mode,
`d = -(mean_s g_ss - g0)/omega0`. Its thermal offsets are
`d sqrt(nbar+1)` and `-d sqrt(nbar)` in the physical/auxiliary oscillator
order. A coupled manifold uses one common origin. An exactly invariant
uncoupled electronic block may use its own origin through the existing
standard electronic-block reduction.

The transformed operators retain `q+d`, `q2+2*d*q+d*d` and
`N+d*q+d*d/2`. The q2 and p2 products retain their exterior ladder state
before projection. Both physical and auxiliary DVR factors, every mixed
potential/momentum factor, and all signed FC/HT operators remain explicit.

The initial Gibbs packet is the independently qualified original packet,
transformed with inverse analytic Weyl matrices. Mixed-canonical local cores
supply direct norms of the omitted rows. Positive Poisson factorial-moment
tail bounds cover the infinite remainder. Their sum and the original
coefficient-conversion bound must fit the unchanged source_error. There is
no packet normalization and no source-completeness tolerance adjustment.

Old requests, operators and checkpoints remain valid and unchanged.
Translated requests receive distinct identities. All existing modal, DVR,
time-grid, tensor, partition and spectral convergence gates remain required.
Passing operator/source tests alone does not qualify a molecular spectrum.
