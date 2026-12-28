# Sparse periodic potentials and adiabatic SAM response

## Inputs and finite acquisition

Large-amplitude motions (LAMs) are defined geometrically. Small-amplitude
motions (SAMs) follow conditional diagonalization after fixing the local LAM
phases and, on a reaction path, the reaction-progress coordinate. All force
derivatives use the same nonredundant internal coordinates and their metric.

Freeze an explicitly approved finite acquisition plan before evaluating the
source. The OH + methanol qualification uses five angular nodes per profile:
0, 60, 150, 210 and 300 degrees. Reference energies, gradients and Hessians
already supply the zero-angle data. Acquire energies and gradients at the
other four nodes. The whole 210-degree geometry is held out from every fit.
No extra angular points are acquired to converge a discrete variable
representation (DVR).

The budget counts angular source nodes. An energy-only analytic PES supplies
its gradients by finite differences; those derivative calls are recorded in
the acquisition implementation. With an electronic backend providing analytic
gradients, each new angular node requires one energy/gradient packet.

## Reference-anchored periodic scalar

The scalar owner is `matrix_dvr.rational_periodic_eg`. With
\(t=1-\cos\phi\), use

\[
 V(\phi)=E_0+
 \frac{g_0\sin\phi+\kappa_0t+\sum_{p=3}^{6}a_pf_p(\phi)}{1+bt},
 \qquad
 f_p(\phi)=\left[2\sin(\phi/2)\right]^p
 \left[\cos(\phi/2)\right]^{p\bmod2}.
\]

These functions are periodic over a full turn. Each fitted feature has zero
value and first two derivatives at the reference, preserving its energy,
angular gradient and curvature exactly. The constraint \(b>-1/2\) keeps the
denominator positive throughout the angular domain. The finite fitting range
is recorded in each result. The angular form makes no claim about radial
dissociation limits.

The numerator coefficients are obtained by scaled linear least squares at
each trial denominator parameter. A bounded scalar minimization determines
that parameter using training energies and angular gradients only. The
gradient row scale is fixed at 0.3 radian. An approximate even numerator may
be selected from the training pair at +60 and -60 degrees when its energy
and gradient parity discrepancy is at most 1 cm-1. The independent 210-degree
test remains excluded. This scalar-profile restriction does not change the
common channel symmetry used to construct internal coordinates.

Accept both training and held-out energy residuals at 10 cm-1. The accepted
training coefficients are retained without fitting the held-out geometry.
The exact anchored Fourier subspace is also available through
`matrix_dvr.anchored_periodic_eg`.

KeyMaker uses the existing `dvr.fit_analytic_surface` action and typed
`matrix.dvr.analytic_surface_request.v1` input, with family
`rational_periodic_eg` or `anchored_periodic_eg`. The immutable acquisition
policy remains `dvr-sparse-analytic-fit.v1`. These fitting owners accept saved
data and contain no source-potential or electronic backend callback.

## SAM forces sharing the periodic shape

The owner `matrix_trinity.periodic_sam_force` fits the angular dependence of
the linear SAM force to amplitude, phase and shape changes of the same scalar:

\[
 \mathbf F(\phi)=\mathbf F_0+\mathbf h\,P(\phi)
                  +\boldsymbol\alpha A(\phi)+\boldsymbol\beta B(\phi),
\]

\[
 P=\frac{V'-g_0\cos\phi}{\kappa_0},\quad
 A=V-E_0-g_0\sin\phi,\quad
 B=-\frac{(V-E_0)t}{1+bt}.
\]

Here \(\mathbf F_0\) and \(\mathbf h\) are the reference SAM force and mixed
angular/SAM Hessian. Both anchors are preserved. Only the amplitude and
shape response vectors are fitted, using the training angular gradients.
The angular derivative convention is +dV/dphi, including in request fields
historically named `torques_cm_per_rad`.

For the positive conditional reference stiffness \(K\), quadratic adiabatic
elimination gives

\[
 \mathbf u_*(\phi)=-K^{-1}\mathbf F(\phi),\qquad
 V_{\rm ad}(\phi)=V(\phi)-\tfrac12\mathbf F^TK^{-1}\mathbf F.
\]

Validate the held-out relaxation energy against the response obtained from
the measured force with every conditional SAM retained. This is a comparison
within the same reference quadratic model. It does not certify its departure
from a fully relaxed source PES, particularly for large SAM displacements.

Select dominant SAMs by their potential and inertia response, retaining
degenerate groups. Compare each reduced DVR against the all-SAM model:
maximum partition-function difference 5% over the declared temperatures and
ground-level difference 10 cm-1. This selection concerns LAM/SAM coupling;
it is distinct from the Primary/Auxiliary/Spectator derivative hierarchy.

## DVR and reaction-path transfer

Every dense potential value is generated from the accepted function. The
adiabatic angular metric includes the geometric rotor motion and derivatives
of its SAM response, with overall translation/rotation removed. Increase the
DVR basis on this fixed function; require less than 1% partition change and
0.1 cm-1 change in the first ten levels. No source acquisition is performed
by this convergence loop.

For the qualified local path transfer, constrain the angular curvature with
each existing IRC Hessian. Transport the SAM response coefficients using the
orthogonal overlap map between the conditional mass-normalized SAM frames;
update the local SAM stiffness, force origin and mixed Hessian. Validate on
angular/force profiles excluded entirely from this transfer. A negative local
angular curvature remains signed in the periodic potential and is handled by
its DVR spectrum.

The methanol study validates the transferred LAM/SAM partition at one withheld
reactant-side IRC image per channel, over 200-600 K. It does not establish
uniform accuracy over every IRC image, every excited level, or temperatures
outside that interval. Joint coupling between separate LAM profiles and the
common statistical energy origin must be checked when assembling complete
molecular partition functions and rates.
