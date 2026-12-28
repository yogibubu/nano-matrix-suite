# Reuse inventory and fixed-operator qualification

The registry, engines, workflows and scientific packages were inspected before
implementation. matrix-numerics.sternheimer owns projected spectral inverse
preconditioning and original-equation response checks. matrix-pyscf owns the
complete native TDA action and the damped two-branch response. The TRINITY
vibronic_recycled_subspace module embeds occupation-basis spectral guesses;
its basis is not an electronic response space. matrix-chem.sparse_krylov owns
explicit sparse ILU, which cannot factor the present matrix-free action.

SciPy already provides GCROT(m,k), including retained vectors and original
operator images for successive right-hand sides. Reuse it rather than implement
a new Krylov solver. Extend the existing matrix-numerics owner to transport its
retained images algebraically when the frequency shift changes. A small
Rayleigh--Ritz projection of already observed original-operator pairs supplies
preconditioner directions nearest the laser. It never replaces the full action.

The existing checkpoint owner can preserve the unfinished SciPy GMRES cycle.
Undoing its saved Givens rotations and the existing spectral/diagonal
preconditioner restores original A V without repeating electronic products.
A fresh action check is required before these pairs enter production recycling.

The wavelength, damping, SCF orbitals, grid, auxiliary fitting, full excitation
space and final native residual threshold remain unchanged. The solver path is
opt-in through MATRIX_PYSCF_RECYCLE_SPACE; zero retains the earlier GMRES path.

For the remaining XC density cost, native `_gen_rho_evaluator`, `eval_rho1`,
`eval_rho2`, `nr_rks_fxc_st`, `nr_rks_fxc` and the TDA density producer were
inspected. Native sparse AO density contraction is retained: on the same three
Ag products it takes 94.85 s, compared with 116.45 s using equivalent balanced
orbital factors. No extra XC implementation or AO-value cache is introduced;
AO evaluation represented only 1.53% of the observed profile.

For off-subspace preconditioner couplings, the shared Sternheimer owner provides
only a projected spectral inverse. LINK's `optimizer_hessian_updates.bfgs_update`
owns the real direct-Hessian BFGS identity for geometry steps; it has no complex
shifted, low-rank inverse API. TRINITY's native harmonic runner uses Woodbury for
thermal Gaussian resolvents, not electronic secant data. Registry/workflow and
engine searches found no generic shifted block-BFGS preconditioner. Extend the
existing Sternheimer owner using the same BFGS identity and SciPy LAPACK solves,
not a new iterative solver or a geometry-optimizer dependency. It changes only
the numerical inverse approximation; original native residual checks remain.

For reliable convergence with finite-precision recycled images, native SciPy
GCROT updates its recursive residual and only refreshes it near its stopping
test. The observed antirresonant solve stalled above that test. Existing
Sternheimer/PySCF GMRES paths already solve the complete original equation.
Reuse SciPy GCROT one outer cycle at a time with an original residual check;
below square-root machine precision, polish with the existing full-space GMRES
and the retained preconditioner, without the approximate coarse projector.
This changes neither the physical operator nor the requested tolerance.

The existing pivoted QR remains the owner of the saved-space compression.
Its smallest retained directions can amplify checkpoint image roundoff, even
when the original-action restart check passes. Check Hermiticity on the raw
normalized pairs first, then retain the largest prefix whose transformed
projection passes the same Hermiticity tolerance. This only reduces optional
reuse; the full electronic equation and native acceptance remain unchanged.
A near-dependent-pair regression independently checks the original solution.

The subsequent live profile attributes 63.2% of samples to native XC, 18.9% to
native fitted Coulomb and 17.9% to the compiled exchange. The already measured
orbital-factor XC alternative was slower and remains excluded. Registry,
workflows, engines and PySCF owner inspection found no transition-charge cache.
Native DF.loop and ao2mo._ao2mo.nr_e2 already provide all transformation kernels.
Extend the existing df_tda cache owner with occupied/virtual transition charges,
using its atomic JSON records, content checksums and partial-block resume.
The singlet Coulomb action is exactly 2 B^T B x for real B. XC stays native;
MATRIX_PYSCF_DF_COULOMB_CACHE=1 opts in and the default remains unchanged.
The new control extends verify_pyscf_df_response_cache with a matched old/new/old
full-action timing and independent native complex-vector check. It must run on
Oracle after the ongoing six-response qualification and timing, never alongside
them. Unit tests cover AO/MO spin factors, complex batches, partial resume,
checksum rejection and the complete native PySCF action without an SCF job.

For the explicit XC optimization request, inspect native nr_rks_fxc_st,
nr_rks_fxc, _gen_rho_evaluator, eval_rho1 and sparse/dense AO contractions.
The earlier signed orbital-factor density evaluation was slower and is not
reintroduced. Instead, project the complete GGA kernel directly between all
occupied/virtual orbitals, using the same grid and native LibXC derivatives.
Cache occupied and virtual values and their three Cartesian derivatives once;
retain all orbitals and grid points. NumPy/SciPy BLAS provides contractions,
PySCF block_loop/cache_xc_kernel provides AO values and functional derivatives,
and the existing atomic/checksummed DF owner provides checkpoint conventions.
There is no reduced electronic space or changed functional. The opt-in path
must retain independent native full-action qualification and a native fallback
for unsupported XC types. Keep it out of the running six-response overlay until
Oracle timing and equivalence controls qualify it.

The final GGA rearrangement reuses both transition-orbital contractions O X and
V X^T for every Cartesian derivative, rather than contracting each derivative
separately. The reverse projection combines weighted occupied gradients before
multiplication by virtual values. This exact product-rule rearrangement reduces
the large forward/back BLAS calls from eight to four. It uses the existing DF
batch packing convention with groups of at most four right-hand sides.

The user explicitly authorized all three final changes: reusable BLAS packing
and work arrays, native AO integral checkpoints, and automatic representation
selection. Reuse PySCF DF.get_naoaux/build and lib.chkfile/addons.load for the AO
integral checkpoint. Persist their exact completed arrays rather than changing
in-core/out-of-core factorization. Atomic records bind molecular, auxiliary,
range-separation and PySCF-version identities and file checksums. Existing
user-supplied fitting data must never be replaced. Automatic selection compares
the two mathematically identical full-space contractions, qualifies agreement
before use and retains one fixed choice for the response run. It changes no
physical parameter, orbital, grid, root filter or response tolerance.
