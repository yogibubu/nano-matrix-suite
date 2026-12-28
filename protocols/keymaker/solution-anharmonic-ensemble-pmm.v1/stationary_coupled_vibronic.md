# Coupled-state stationary vibronic references

`matrix_trinity.coupled_vibronic` supplies a finite retained-space owner compatible with the existing solution-reference schema and Keymaker `assemble` stage. The immutable protocol manifest is unchanged. No quantum propagation, AIMD, experimental gap fitting or new molecular calculations are introduced.

## Operators and preparation

`linear_vibronic_hamiltonian(Hn, Q, E, G)` constructs, in electronic-major order,

`H = I_e ⊗ Hn + E ⊗ I_n + Σ_k G_k ⊗ Q_k`.

E contains consistently defined electronic origins and constant interstate coupling. Q contains signed projected coordinate operators; G contains Hermitian diagonal tuning and off-diagonal coupling coefficients. Shared coordinates preserve correlations between tuning/coupling channels. Scalar positive spectral densities alone do not determine their relative phases, signs and cross-correlations; these are not guessed. Hn may contain already completed anharmonic and curvilinear kinetic terms. A signed discretization of the harmonic bath used in Bashirova et al. (JCP 164, 174308, 2026; DOI 10.1063/5.0320024; methodological details also inspected in the author preprint, DOI 10.26434/chemrxiv-2026-g7sqp) fits this operator form. The present code does not reproduce that paper's complete sampled bath or molecular results.

`coupled_vibronic_reference` joins completed initial states and optical operators with this final coupled manifold. Supply a common nuclear-basis identity and consistent metric/force-field/reference provenance. Operators have `(electronic, final nuclear, initial, components...)` order, including any FC/HT terms and external-state dressing from their owner. Separate adiabatic eigenstate lists do not establish a common basis. For a PDVCI reduction, coupling operators as well as optical operators must be consistently dressed/projected; completion of isolated diagonal blocks is insufficient to infer external interstate dressing. No new electronic points or changes of kinetic metric are made.

The diagonalization then uses the existing finite-model thermal transition owner. The two-state electronic block alone at a frozen geometry is not the complete nuclear-electronic problem. A 1..256 state budget bounds this adapter; it is not a full-product molecular calculation or a proof of basis/bath convergence. No convergence settings of existing GVPT2, DVR or PDVCI producers are changed. A curvilinear kinetic coupling in an adiabatic Born–Huang representation is a different operator representation; do not add it again to an already diabatic LVC Hamiltonian.

## Raman and fluctuations

`coupled_raman_reference(reference, laser_wavenumber_cm, gamma_cm)` uses the coupled eigenstates as coherent Kramers–Heisenberg–Dirac intermediates, with both time orderings by default. It returns a lower-surface polarizability reference consumed by the existing Raman channel, orientation invariants, vacuum photon prefactors and thermal populations. The one positive scalar intermediate HWHM is basis invariant and is distinct from the final spectral rendering width. No resonance ROA, solvent local-field factor or missing intermediate surface is inferred.

CYPHER/Keymaker consumes the coupled absorption reference directly. PMM final-surface perturbations act on the entire joint electronic/nuclear basis, including off-diagonal solvent terms. For Raman fluctuations, recompute the reference-frequency KHD operator with the perturbed intermediate matrix and provide its member-minus-reference operator difference in the matching lower basis; a scalar final Raman line shift cannot substitute for a changed resonant denominator. The reference correction must vanish at the representative.

The same finite-model spectral response can be written as a thermal stationary sum or a Fourier-transformed correlation function. Their equivalence does not make a short retained basis equivalent to a converged continuum-bath T-TEDOPA calculation. Time-resolved state populations, relaxation rates and homogeneous solvent dynamics are not inferred from a static ensemble.

## Verification

The existing 170-test owner suite was verified on Oracle before this extension. Twelve added tests compare the uncoupled limit, analytic resonant intensity borrowing, complex electronic-basis covariance, independent matrix resolvents, coherent resonant/antiresonant Raman and the existing SATI harmonic FC/HT owner including absolute prefactors. They also check finite-temperature PMM and actual registered Keymaker ensemble consumption. See the accompanying qualification report. Synthetic interface results remain outside the Perspective.

## Exact thermal purification of the harmonic LVC reference

For the explicitly authorized pyridine comparison at 300 K,
`matrix_trinity.thermofield_lvc` evaluates the same stationary thermal trace
without enumerating the initial Boltzmann eigenstates. It introduces auxiliary
oscillators, not additional molecular modes. In dimensionless S0 coordinates,
let the initial linear term be `g0_k q_k`, final electronic origin be `E`, and
final signed tuning/coupling matrices be `G_k`, all in cm^-1. With
`R_k = G_k - g0_k I`, translation to the initial minimum gives
`Ebar = E - sum_k (g0_k/omega_k) R_k`. The purified operator is

`L = Ebar + sum_k omega_k (b_k† b_k - c_k† c_k) I`
`    + sum_k R_k [sqrt(nbar_k+1) Q_bk + sqrt(nbar_k) Q_ck]`,

where `nbar_k = 1/(exp(omega_k/kBT)-1)` and
`Q=(a+a†)/sqrt(2)`. The zero-point terms cancel between physical and auxiliary
oscillators. The optical source is the doubled oscillator vacuum with the
unchanged electronic transition dipoles. Its Gaussian-broadened spectral
measure is the original thermal absorption trace. No time-dependent electronic
populations or relaxation rates are inferred.

The executable owner builds complete weighted oscillator spaces using compiled
integer counting/ranking and CSR construction; no allowed Hamiltonian
coefficient is selected by magnitude. Oscillators with identically zero
coupling factor out exactly. The application restores proved C2v selection
rules, records the removed finite-precision components and checks that this
does not change the completed harmonic VG reference. Increasing the occupation
budget changes only the numerical representation. Exactly disconnected CSR
graph components may be restricted independently without changing the model.

Stationary three-vector Gauss–Lanczos quadrature uses the positive Gaussian
spectral measure and successive whole-profile checks, following the existing
`vibronic_sparse.lanczos_gaussian_spectral_density` recurrence. A complete small
molecular eigensystem independently checks this recurrence; a harmonic thermal
trace with a nonzero initial force checks the purification. The actual
uncoupled molecular limit is compared with the completed 27-mode harmonic
reference. Quadrature convergence alone does not qualify the occupation basis:
report successive basis differences and the uncoupled analytic discrepancy.
All curves retain the same MC-DFT vertical energies, 300-K initial ensemble,
H20 nuclear fields and FC optical properties, with Gaussian sigma 50 cm^-1.
The A2-only comparison contains B1–A2 and B2–A2 edges; a direct B1–B2 edge and
the separate DVR treatment are outside this comparison.
