# Finite two-torsion qualification

Protocol: `dvr-sparse-analytic-fit.v1`. All computation runs on the verified
host `oracle.sns.it`; Gaussian jobs use the explicitly approved routes,
32 threads and 128 GB each, with at most two concurrent jobs.

## Electronic data

1. Preserve the original 24 completed scan jobs: eight training and four
   reserved geometries per surface.
2. Use the two approved force checks at the supplied reference geometries
   to assess compatibility of reference energies and gradients. The old
   reference fields are retained as provenance; their Hessians are omitted
   from the coherent new energy/gradient fit.
3. Add only the eight explicitly approved axial points: relative angle pairs
   `(30,0)`, `(90,0)`, `(0,30)`, `(0,90)` degrees on each surface. These
   resolve axial aliases of the uniform 60-degree grid. The total acquisition
   was 34 new electronic calculations, including the two reference checks.
4. Six explicitly approved S1 points resolve the mixed and near-degenerate
   region: (85,90), (95,90), (90,85), (90,95), (30,60), (60,30) degrees.
   This completed acquisition contained 40 electronic jobs.
5. The user explicitly approved promotion of the four original failed S1
   controls into training and four NEW independent controls at (15,15),
   (45,30), (30,105), (89.9375,90.0625) degrees. The finite total is 44 jobs.
   Preserve each original data role in the artifact. The qualified S0 model
   and its original independent controls are retained.
6. Freeze all S1 candidate parameters and their energy/gradient forecasts
   on the 23 existing S1 geometries BEFORE starting the four new controls.
   Archive the exact proposal hash, UTC freeze time, driver hash and models.
   The four new controls never enter coefficient fitting or parameter
   estimation. A failed independent check does not authorize changing frozen artifacts or using control values in their fitting objectives.

## Surface construction and acceptance

Reuse Architect's multidimensional Fourier surface and exact derivative
rows. Its integer wavevectors retain a period of pi for each phenyl rotor.
Reference energy and both reference torques are exact linear constraints.
Axial orders up to four and mixed orders up to two are explicit candidates;
their training ranks are recorded. An unidentified free parameter rejects a
candidate. No coefficient is inferred from a currently reserved geometry.

For S1 the frozen alternative family contains scalar periodic Hermite kernels
and periodic residual kernels with a local positive two-root splitting prior.
The prior uses the four surrounding near-gap geometries and the explicitly
promoted center; it is an interpolation, not a nonadiabatic dynamical model.
Its positive splitting floor is fixed at 0.1 cm^-1 to remove an unidentified
parameter, with five nonlinear parameters checked for rank. The smooth
residual uses every approved training energy and torque. Candidate kernel
lengths are 0.3, 0.5, 0.7, 1, 1.5, 2, 3; relative regularizations are 1e-8,
1e-10, 1e-12. Reference energy and torques are exact constraints. There is
no global-reflection constraint; each rotor is pi-periodic.

The frozen-family selection order is scalar before affine, diagonal and full
local centroids, then largest kernel length and largest regularization among
candidates satisfying every fixed gate. Selection after independent checks
chooses among unchanged archived models; it does not optimize parameters
against the controls. Full-period landscape inspection is additionally
required before any nuclear spectrum is produced.

Both training and reserved observations must satisfy maximum errors of
50 cm^-1 in energy and 250 cm^-1/radian in each torque. Among candidates
passing these fixed criteria, select the smallest number of free parameters
(name breaks a tie). Do not select a model by minimizing its reserved error.

Audit the accepted analytic surface over a full period: an 81 by 81 energy
grid, periodic closure, and stationary minima reached from 81 initial
points using analytic gradients. Record the minima and their Hessian
eigenvalues. Inspect their physical torsions before using a nuclear solver.

Every intermediate or dense nuclear grid evaluates the frozen analytic
function only. No electronic midpoint acquisition is part of convergence.
Any further electronic acquisition requires another explicit finite-budget
approval. A fit qualification is an energy/gradient result; nuclear basis
and spectrum convergence are separate calculations.

## Authorized emission-domain qualification (1 November 2026)

The user approved: **Qualifica lo spettro di emissione (consigliato)**.
This changes the qualification target to the populated emission domain, with
no additional electronic points and an unchanged total budget of 44 jobs.
The failed global S1 energy/torque qualification remains recorded. No reserved
control enters coefficient fitting. Reuse frozen candidate 48 and the qualified
S0 Fourier field. Verify the emitted profile against torsional basis size,
thermal trace completeness and high-region perturbations. Preserve the two
explicit rotor coordinates and exclude their subspace from the harmonic bath;
report the resulting factorized composite and optical-operator scope explicitly.

## Authorized optical and bath-response refinements

The user approved all three refinements: one common temperature (298.15 K),
the complete linear rotor/bath FC/HT operator, and the dominant rotor/bath
forces extracted from completed Cartesian gradients. No electronic acquisition
or new electronic keyword is authorized or needed. The frozen torsion fields,
training/control partition, electronic gap and absorption shift remain fixed.

The linear bath-force fit has eight periodic coefficients per mode, anchored
to zero coupling increment at the reference. Its fitting weights are
1/(1+(V/1500 cm^-1)^2), evaluated on training energies only. Rank forces by
initial-density-weighted g_j^2/(2 w_j) on each surface separately. Compare
3-force and 6-force controls, then cumulative 95% and 99% selections against
all 88 forces. A reduced selection must pass the existing 1% profile and
5 cm^-1 centroid gates; otherwise retain the complete response. No experimental
observable enters selection. The response is the explicitly adiabatic harmonic
completion -g_j^2/(2 w_j), plus the thermal diagonal Born-Huang displacement
term. It is not a full coupled torsion/bath VCI calculation.

Check nuclear basis changes independently, retain signed optical interference,
recover the old correlation when rotor derivatives vanish, and inspect the
response-corrected potential for additional minima within the accepted domain.

## Explicit response and translated optical fibers (authorized 1 November)

No new electronic data are acquired. The existing selected 16/24 force sets
are retained. On each surface, qualify the strongest response below 300 cm-1
and then that mode together with the leading force contribution. Contract the
unchanged active PES on saved torsional eigenstates and couple these modes to
oscillator number states using the shared total-quanta Galerkin machinery.
Remove the selected modes' own adiabatic response before adding their explicit
linear force; keep the other modes' response. Compare the first 24 levels at
zero bath temperature, including occupation-dependent `(2n+1)` diagonal
Born-Huang terms in the adiabatic reference. Converge the contracted active
space (96,160,256,384,512) and total oscillator quanta (6,10,14). Fixed numerical
gates: 1 cm-1 for the ground/excitation changes; residual below 1e-5 cm-1.
This low-energy audit is distinct from a full finite-temperature coupled VCI.

For optics, translate each state's harmonic fibers by `d_s(q)=-g_s(q)/w_s`.
Use the same selected modes as in its active Hamiltonian. Curvatures and the
bath Duschinsky map remain at their reference values. The effective Gaussian
shift is `k(q)=k+A*d_i(q)-d_f(q)`, with
`A=diag(sqrt(w_f))*J*diag(1/sqrt(w_i))`. The linear dipole includes its initial
fiber displacement. A cross-source Bargmann contraction retains the full
bath mode mixing, temperature, and signed FC/HT interference. It shares a
single Gaussian factorization per time across all interpolation nodes.
There is one bath trace, without duplicated oscillators or an occupation cap.

Interpolate the *transition amplitudes* in the two torsions, not the spectrum
or the potential, using Chebyshev-Lobatto cardinal functions. Retain signed
cross traces of all cardinal operators. Converge interpolation order and sine
basis independently against the existing profile gates: unit-area L1 <=0.01,
peak difference <=0.01, centroid difference <=5 cm-1. Also check the local
zero-time optical sum rule and a halved energy histogram bin. Recover the old
88-mode reference trace at zero displacement and compare translated 1D FC/HT
kernels with independent oscillator coordinate quadrature. All spectral
comparisons retain 298.15 K, sigma=100 cm-1, and the fixed absorption-derived
translation; the emission is never refitted.
