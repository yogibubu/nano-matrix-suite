# Target-level acquisition and quadraticized sampling

Approved user scope, 19 November 2026. Compute production jobs on verified Oracle
or MAC-STUDIO. Reuse the electronic and numerical archives.

## Fixed acquisition rule

1. Freeze the largest requested quantum number before fitting or experiment.
2. Use the local harmonic curvature and inverse kinetic metric to set the
   oscillator scale. The existing cubic fixes the Morse planning parameter
   alpha = -K3/(3 K2). This envelope selects geometries; the electronic energies
   define the fitted potential.
3. Include all requested states plus one guard level. Use analytic planning
   wavefunctions with discarded probability 1e-8 to choose radial endpoints.
4. Acquire six radii: the reference, two compressed and three elongated points.
   Compare inverse-distance and quadraticized spacing on identical endpoints.
   All other choices are fixed: energies/gradients, reference K2/K3/K4, fit,
   masses and kinetic operator. Select the production spacing from the HF
   electronic/representation control, not agreement with measured bands.
   The fixed stretching default is inverse-distance spacing; HF gives maximum
   representation errors of 0.12346 versus 0.15739 cm-1 up to v=5. Both pass
   0.2 cm-1. Quadraticization remains the common shape/domain description
   and is available explicitly for acquisition in other coordinate families.
5. Reuse energies and gradients from existing electronic calculations. The
   degree-six interpolation in x=1-Re/R is piecewise and globally C4; it retains
   the exact input force and K2/K3/K4. It requires no Hessians at new radii. All real stationary points are
   checked analytically in every interpolation segment; an extra well or
   incorrect end slope blocks variational use.
6. Compute the dense DVR potential only from this interpolant, within its
   acquired interval. Check grid convergence and inward-wall sensitivity for
   every requested level. Keep potential representation, electronic error
   and vibrational convergence separate in the evidence.
7. The unchanged local quartic jet permits reuse of the full VP2TD X and
   property reference during variational promotion. If a higher electronic
   curvature changes the common field, build that final reference once before
   freezing X; refinement never recomputes external perturbative states.

`matrix_trinity.spectroscopic_sampling.plan_stretch_sampling` is registered as
`trinity-targeted-coordinate-sampling.v1` in the KeyMaker catalog.
`matrix_trinity.radial_interpolation` supplies the shared fixed-jet interpolant.

## Other coordinate families

The implementation reuses LINK's separable Morse, Gaussian and periodic maps
from Barone, *Reconciling chemical locality and harmonicity through local
metric transformations of curvilinear coordinates*, accepted proof,
DOI https://doi.org/10.1063/5.0361637, Eqs. 3–11.
Gaussian maps apply to declared even distortions. Periodic variables retain
full-period coverage; sine maps are used branchwise. Coordinate metadata and
physical domains determine the family, rather than measured band positions.
The HF numerical calibration concerns stretching, while analytic tests verify
map inversion and metric/force transport for all three families.

## Coupled-cluster sampling

`trinity-curvilinear-cc-curvatures.v2` realizes optimized steps in the
quadraticized variable while returning forces and curvatures in the original
frozen revDSD curvilinear coordinates. The existing optimized-step owner sets
inner and outer step sizes. Both electronic levels use the same geometries.
At a unit-Jacobian anchor, Morse maps require

    H_qq = H_uu - alpha * g_u.

The force is retained. Gaussian and periodic odd maps have zero second
map derivative at the origin. The default outer coupled-cluster pair gives an
independent Richardson check, including the slope; these checked quantities
are returned as the primary derivatives. The inner-CC/outer-DFT estimate is
retained separately for its explicit comparison. The physical nuclear
kinetic operator is retained; an optimization trust metric is not a nuclear
mass metric. If a DVR is expressed in the sampling coordinate, transform its
physical metric using G_u = J G_q J^T and the corresponding quantum measure.

The HF benchmark uses identical acquired endpoints and the same C4 sextic
interpolation for both designs. Grid and inward-wall controls apply to each
transition. Actual CCSD(T)-F12c energies check derivative transport against
an independent physical-coordinate outer shell. The spectroscopic calibration
results and replay archive are in the accompanying manuscript repository.

Validation on Oracle: 12 focused tests pass, including exact reconstruction
of an independently specified nonstationary sextic potential, C4 continuity,
nonzero-force CC curvature transport for Morse/Gaussian/periodic maps,
full-period coverage and kinetic-energy covariance. The HF grid changes are
below 1e-7 cm-1 and inward-wall changes below 0.002 cm-1 through v=5.
Checked CC forces/curvatures sampled in physical and quadraticized variables
produce transition differences below 0.059 cm-1 through v=5 on the same fit.
These numbers concern numerical representation and derivative transport;
the electronic model is compared with experiment separately.

The independent revDSD cross-controls use the other design's three interior
points, already acquired for this comparison. Inverse-distance spacing has
maximum energy / oscillator-scaled gradient errors of 5.723 / 2.939 cm-1;
quadraticized spacing gives 46.618 / 107.587 cm-1. This independent electronic
check also favors the fixed inverse-distance stretching default.
