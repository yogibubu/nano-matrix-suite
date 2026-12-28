Chemical master equations: shared finite-grain implementation
============================================================

Scientific interface
--------------------

The public module is ``matrix_kinetics.master_equation``. Electronic structure,
force-field construction, vibrational statistics and rotor calculations remain
with their existing owners. This module consumes their completed results.
The package requires SciPy 1.12 or later for the explicit ``rtol`` interface
used by the iterative solvers; see the `SciPy 1.12 release notes
<https://docs.scipy.org/doc/scipy-1.15.2/release/1.12.0-notes.html>`_.
MPI and extended precision remain optional installation extras.

``StateMeasure`` contains occupied grains, absolute energies, widths, log state
counts, included statistical sectors and optional integer or half-integer J.
Counts are integrated weights in a grain, rather than densities per cm-1.
``from_rovibrational_counts`` reads the resident ROVIB convention without
recalculating the spectrum. Magnetic, spin and symmetry weights are included
once in the supplied counts and fluxes. The generic half-integer interface does
not supply missing OH fine-structure dynamics or angular eigenchannels.

For a common grain width dE, a dimensionless cumulative reaction probability
N gives k = c dE N/g in s-1, with c in cm/s and g the grain state count. Both
directions of an isomerization use one N on matching absolute-energy/J grains.
Different energy references or incompatible grains are rejected. Bin-center
Boltzmann factors define the finite-grain approximation; energy resolution and
domain convergence require upstream qualification.

The convention is dp/dt = M p + s, with source states in matrix columns.
Off-diagonal entries are nonnegative. Closed columns sum to zero; open columns
sum to minus the explicitly named product/reservoir loss. Sources describe
fixed reservoirs. Reagent depletion requires an outer concentration model.

The association flux and reverse dissociation share one capture N. The
reactant-pair partition density q_A q_B/V_thermal, in cm-3 and on the same
energy reference, fixes the absolute association rate. The incoming population
is proportional to g(E,J) exp(-beta E) k_diss(E,J). No fitted rate normalization
or extra 2J+1 division is introduced.

Collisions and solvers
----------------------

``ExponentialDownOperator`` integrates its downward exponential over each
target grain. Upward transitions follow thermal detailed balance. A common
normalization bounds all departure probabilities by one; the balance is a
null collision. Its alpha parameter describes the downward proposal, and is
not automatically identical to a finite-domain conditional mean energy loss.
This convention must be matched when transferring bath parameters from other
programs. The full finite-domain tail is retained.

Native bidiagonal solves evaluate the two semiseparable recurrences in O(N)
time/storage. Signed logarithmic recurrences cover extreme dynamic ranges.
Exact right/left null components are removed before subtracting large fluxes.
The numerical treatment does not alter the physical kernel.

In a stiff bath the stationary solver retains p = U a + z, with U the thermal
distributions of collision-connected components and W z = 0. It evaluates
chemical fluxes on the full population and collisional fluxes on z alone,
using C U = 0 and W C = 0. Thermal and deviation arrays are both returned.
This avoids rounding away a small chemical departure before multiplying by
a large collision frequency; no reaction-rate tolerance is relaxed.

``resolved_bath_operator`` evolves E and J through separate energy jumps at
fixed J and angular jumps at fixed E. This is a declared separable bath model.
Correlated simultaneous E,J transfers can be supplied as qualified pairs to
``add_thermal_pairs``. No correlation model is inferred from alpha alone.
Contributions from different bath gases are summed at the operator level.
The supplied frequency function is the standard SI hard-sphere expression;
it does not silently add a Lennard-Jones enhancement.

``BathCoupledEquation`` combines sparse chemistry and matrix-free collisions.
It supports stationary injection, sparse exponential population evolution,
integrated product yields, and chemically significant eigenmode projection.
Stationary solutions require every source-reachable terminal class to have an
exit. Disconnected, unpopulated classes remain zero. Metastable populations
at finite observation time are treated by propagation, rather than by silently
declaring a low-energy grain stabilized.

Time evolution selects an order-16 rational exponential for stiff reversible
networks and the Taylor exponential for modest stiffness. Eight complex shifted
solves per observation interval evolve populations, constant injection and
integrated counters together. Thermal populations are eliminated algebraically
before solving for collisional deviations; this avoids mixing chemical and
collision scales in one iterative norm. Independent named losses remain
separate from rounded collision diagonals. The implementation retains the full
collision kernel and reports shifted-system residuals and iteration counts.
Component thermal normalization and departure bounds use segment reductions
with O(states + components) setup, including disconnected grains. Invalid
iteration budgets, tolerances and nonfinite or zero shifts are rejected before
an iterative solve starts.
Nonthermal irreversible internal driving requires the Taylor method; the
negative-real-axis rational approximation is not qualified for that spectrum.
The rational coefficients follow Pusa, Nucl. Sci. Eng. 182 (2016), 297--318,
DOI 10.13182/NSE15-26. Closed-form high-frequency limits, independent dense
exponentials, hot populations, sources and product counters provide numerical
checks; these checks do not establish molecular accuracy.

Chemical mode reduction is qualified only when chemical and relaxation
timescales separate, eigenpair residuals are small relative to the resolved
decay rates, the population projection is conditioned, and off-diagonal
phenomenological rates are nonnegative within numerical precision. Negative
rates are not clipped. Failure returns an explicit unqualified reduction and
population dynamics remain available. A symmetric metric that underflows
requires a qualified domain reduction or higher precision; no arbitrary
Boltzmann floor is added. The double-precision mode solver does not imply an arbitrary-precision
eigensolver or a general shift-invert preconditioner. The separately bounded
original-coefficient precision path is described below.

``lump_conformers`` sums matching E,J state counts and constructs R and L with
R L = I, K = R M L. For the specified microcanonical-equilibrium preparation,
the finite-time L1 population error is bounded by t ||M L - L K||_1. The
operation reports whether the requested error budget is met. Counting the
same torsional wells as both conformers and a DVR spectrum remains forbidden.

Capture and force-field ownership
---------------------------------

``matrix_architect.capture_refit`` fits exponentially decaying corrections
around the existing ZAFF prior. It retains the prior's electrostatic and
dispersion asymptotes. Energies, gradients and curvatures may be fitted with
all validation jets withheld. Three to five radial positions are selected
before acquisition, equally spaced in R^-n. The physical interaction determines
n; two polar fragments require their anisotropic R^-3 term. No adaptive source
acquisition is performed. Dense values come from the analytic model.

``matrix_zaff.fragment_capture_tail`` reuses the resident dipole tensor for
permanent dipole coupling, leading scalar-polarizability induction, and a
supplied dispersion C6. Fragment moments, polarizabilities and C6 require
provenance. This long-range representation does not replace short-range
exchange, higher multipoles or an independent molecular capture validation.

Capture providers include:

* An exact classical -C_n/R^n baseline for n > 2.
* Numerical isotropic centrifugal capture with thermal energy quadrature.
* A radial canonical variational surface with supplied angular quadrature.
* Microcanonical variational counting from supplied angular-adiabatic channels
  at fixed J, including degeneracy weights exactly once.

The radial surface is a restricted spherical dividing surface. It is not a
general multifaceted VRC-TST implementation. Angular eigenchannels and a
converged orientation measure must be supplied by the appropriate owner.
Analytic radial searches inspect all basins resolved by a fixed logarithmic
mesh and fail when the selected minimum is not bracketed.

The single-complex low/high-pressure limits are evaluated directly from the
capture and tight-channel CRPs. The complex density cancels from these two
limits, but remains essential at intermediate pressure. Sub-asymptotic complex
energies contribute after thermalization: a spectrum built only above separated
reagent zero is insufficient for the general high-pressure model.

Execution and qualification
---------------------------

An explicit JSON request can be run with::

    python -m matrix_kinetics.master_equation input.json output.json

This command launches no electronic calculation. It reuses states and bath
shapes across pressure points. Results include capture, return and product
rates, branching fractions, mean residence time, reachable state count,
stationary residual and conservation diagnostics.

Production mode requires evidence for complex statistics, capture flux, tight
channel fluxes, reactant thermochemistry, collision parameters and energy
domain. ``numerical_diagnostic`` explicitly distinguishes a software exercise
from qualified molecular predictions. ``audit_input_artifacts`` checks explicit
upstream qualification fields and hashes without interpreting file existence
as scientific validity. This API is available to callers in all tools; an
additional automatic KEYMAKER route has not been registered in the frozen
protocol catalog by this change.

Collision and rate-normalization conventions
--------------------------------------------

``PairNormalizedExponentialOperator`` provides the default MESS pair-normalized
exponential convention on the complete supplied energy domain. For E_h > E_l,
the downward rate is nu a_h exp[-(E_h-E_l)/alpha], and the upward rate follows
thermal detailed balance. The local factor a_h is the inverse of one plus
the summed downward proposals and their reverse partners at fixed h. This
differs from a globally normalized bin-integrated probability. Both models
retain their names and are chosen explicitly. The new convention evaluates
its normalization and action with native bidiagonal recurrences, retaining
O(N) storage and cost. Extreme ranges use a signed logarithmic calculation.

``lennard_jones_collision_frequency`` uses Lorentz--Berthelot mixing and the
three-term Neufeld Omega(2,2) transport integral. It is distinct from the
hard-sphere provider. In a request, a well/bath item may specify
``collision_model: "lennard_jones"`` with ``well_sigma_angstrom``,
``bath_sigma_angstrom``, ``well_epsilon_K`` and ``bath_epsilon_K``.
``energy_model: "pair_normalized"`` selects the alternative transfer kernel.
Defaults preserve the original hard-sphere and bin-integrated conventions.

Chemical-mode results include named ``product_rates_s1`` in addition to the
interwell generator. ``canonicalize_mode_rates`` converts these finite-grain
flux coefficients to independently supplied canonical well partition functions
at the same temperature, absolute energy reference and statistical sectors.
Each source-well column is multiplied by Q_grains/Q_canonical. This changes
the rate normalization, not the eigenvalues or finite-grain population dynamics;
both results remain explicitly distinguishable. The routine rejects an
unqualified mode reduction or incompatible energy reference.

Qualification evidence
----------------------

Parallel execution and bounded memory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``run_request`` accepts an ``execution`` object, for example::

    {"workers": 16, "threads_per_worker": 1, "cpu_budget": 24}

Independent temperature blocks execute in spawned processes. Each block builds
its temperature-dependent bath operators once and scales them over pressures.
If there are fewer temperatures than workers, pressure blocks are also split.
All coupled wells and E,J transfers remain in the same numerical problem.
Scheduling therefore does not impose a new physical separation. Results retain
temperature-major, pressure-minor input order, and worker failures propagate.

The default ``workers: "auto"`` uses up to ``max_workers`` (default 8), bounded by
available conditions and CPU budget. It retains one worker for small requests:
the work estimate is total state count times temperature-pressure conditions,
with ``minimum_state_conditions_per_worker`` defaulting to 65536. This is an
overhead heuristic, not an accuracy criterion; explicit workers override it.
``threadpoolctl`` limits numerical-library threads in
the parent and each worker; workers times threads cannot exceed the declared
CPU budget. Library callers using spawned workers must protect their executable
entry point with ``if __name__ == "__main__":``. The supplied command-line entry
point already does so. Worker state copies increase memory with worker count;
set a smaller worker limit for large state measures.

Collision recurrences reuse their bidiagonal factors, thermal null vector and
exponential coefficients. Their persistent storage and action cost remain
linear in state count. Chemical eigenmodes use only the required eigenpairs.
For directly supported operators with at most 128 total states, bounded
vectorized assembly and a selected dense eigensolution avoid iterative overhead.
Large problems retain the matrix-free calculation.

``benchmark_tumme.py`` compares complete chemical-eigenmode solutions for one
and two wells, equal microscopic inputs, double precision and one numerical
thread in each implementation. TUMME receives its collision kernel already
assembled outside the timer; our timed path includes operator construction.
One warm-up is excluded and three alternating-order repetitions are retained.
The independently implemented reference remains unmodified.
``benchmark_parallel.py`` measures the complete pressure-grid call, including
process startup and result collection. These timings establish speed on the
specified numerical problems, rather than universal molecular performance.

See ``docs/reports/chemical_master_equation_20261101`` for source hashes,
host identity, tests, TUMME solver comparison and bounded scaling measurements.
The original TUMME sources are unmodified and stored outside this repository.
The comparison exercises its CSE solver on identical microscopic coefficients;
it is not a comparison of independently constructed molecular models.

The OH + CH3OH application has a separate input audit and long-range source
diagnostic. Existing high-pressure channel calculations are not automatically
reclassified as a complete pressure-dependent E,J calculation.

The independent MESS comparison builds its original source revision
``9aae7eb92867110d4c99e7894782aa3ee9fe7578`` with an external platform-specific
build description. No MESS source is patched. Its native state tables are
analytic test inputs, not molecular predictions. Independently constructed
kinetic matrices, eigenvalues, interwell and named product rates are compared.
Reference unit constants are read from its source and mapped explicitly;
canonical partition functions follow analytic integrals of the supplied DOS.
No rate-fitting factor enters the comparison.

MESS process timings include startup and standard input/output, excluding
kinetic-matrix export. Separate direct-method CPU timings and an external
adapter to its unmodified full-spectrum eigensolver exclude process startup.
The adapter excludes matrix input/output. These timing scopes remain separate;
process timings are not presented as pure eigensolver timings.

``master_equation_reference_coverage.rst`` records the functional acceptance
contract and the remaining owner connections and algorithms. The source keyword
inventory is distinct from full scientific and numerical parity qualification.

Literature informing the implementation
---------------------------------------

* Nguyen, Ruscic and Stanton, JCP 150, 084105 (2019):
  https://doi.org/10.1063/1.5081827 (fixed-J capture/complex competition).
* Georgievskii, Miller, Burke and Klippenstein, JPCA 117, 12146 (2013):
  https://doi.org/10.1021/jp4060704 (chemical eigenmodes and multiwell reduction).
* Nguyen and Stanton, JPCA 124, 2907 (2020):
  https://doi.org/10.1021/acs.jpca.9b11379 (fully E,J-resolved models).
* Zhang, Xu and Truhlar, CPC 270, 108140 (2021):
  https://doi.org/10.1016/j.cpc.2021.108140; TUMME 2023 release:
  https://doi.org/10.5281/zenodo.7943284.
* Jasper, Faraday Discuss. 238, 68 (2022):
  https://doi.org/10.1039/D2FD00038E (physical collision-efficiency models).
* Singal et al., Proc. Combust. Inst. 40, 105779 (2024):
  https://doi.org/10.1016/j.proci.2024.105779 (bath-composition effects).
* Vari, de Falco and Cavallotti, JCTC 21, 10373 (2025):
  https://doi.org/10.1021/acs.jctc.5c01288 (efficient potential evaluation in VRC-TST).
* Chen, Wang and Wang, PCCP 28, 7201 (2026):
  https://doi.org/10.1039/D5CP05023E (conformer grouping in RRKM-ME).
* Salzburger et al., PCCP 28, 12172 (2026):
  https://doi.org/10.1039/D6CP00705H (radiative and multiwell modeling).
  Radiative absorption/stimulated-emission extensions are not supplied here;
  existing spontaneous downward cascade capabilities retain their own owner.

Shared dynamics, driving and observables
-----------------------------------------

``evolve`` is the common implementation used by both generator classes. It
propagates ``M p + source`` and appends sparse counting rows to the Krylov
operator. Named product yields, source-grain E,J distributions and photon
counts use the same evolving population. Additional photon counters do not
enter the population conservation sum. Optional supplied product-state
allocations must sum to unity for each reactive source grain.

``prepare_population`` provides canonical and finite-window microcanonical
populations, optional well probabilities and J selection. ``absorption_probabilities``
returns eventual sink probabilities and integrated residence. ``bound_population``
reports population below supplied dissociation thresholds at the specified
times; it does not introduce a permanent stabilization sink.

Radiation operates on resolved ``StateMeasure(kind='levels')`` inventories.
Spontaneous and stimulated emission give ``A*(1+n)``; absorption gives
``A*n*g_upper/g_lower``. A Bose field or explicit nonthermal photon occupations
is supplied. ``add_gvpt2_radiation`` consumes the actual TRINITY rate reference;
its energies, allowed transitions and degeneracies are checked. Resolved
levels cannot be substituted into the finite-grain CRP/DOS formula.

General network requests
-------------------------

The original association request remains supported. The additional schema
``matrix.kinetics.master_equation.network_request.v1`` supports
``time_evolution``, ``stationary``, ``absorption``, ``chemical_modes`` and
``low_eigenvalue``. Wells, product channels, directed transitions, thermal
pairs, radiation and fixed-concentration association reservoirs are explicit.
The same production qualification gates apply to each physical input used.

Both schemas run through::

    python -m matrix_kinetics.master_equation input.json output.json

MPI scheduling uses the optional ``master-equation-mpi`` dependency::

    mpiexec -n 4 python -m matrix_kinetics.master_equation input.json output.json --mpi

Each rank solves complete T,p conditions; E,J coupling is never divided into
independent J calculations. CPU budgets apply per host and are divided
between colocated MPI ranks. Results are gathered in input-grid order.
Failed conditions are collected before all ranks raise. A killed rank remains
the MPI launcher's responsibility.

``execution.checkpoint_directory`` enables per-condition restart through the
existing CORE scientific-state cache and atomic writer. Keys include physical
inputs, solver settings, local source hashes and numerical runtime versions.
Scheduling and grid expansion do not invalidate completed identical conditions.
Changing the physical model or implementation creates a new cache identity.

Additional collision conventions and reduced kinetics
-------------------------------------------------------

``PairNormalizedMixtureOperator`` combines weighted exponential proposals
before normalization. Its coefficients and rate tables are independently
checked against native MESS Fraction/Factor inputs. Normalizing each component
separately would define a different model.

``RecursiveDownExponentialOperator`` constructs the constant-collision-rate
recursion from high to low energy. Its default policy rejects infeasible
normalization. Explicit ``infeasible_policy='renormalize'`` reproduces the
nontruncating reference option: new downward proposals vanish at affected
grains and their actual departure frequency can exceed the nominal frequency.
The affected energies are recorded. ``RecursiveUpExponentialOperator`` uses
``1/alpha_up = 1/alpha_down + hc/kT`` and the reverse energy recursion.
These models retain complete tails and O(N) actions. Native reference matrices
and product/interwell rate tables are checked separately for both directions.

``low_eigenvalue_reduction`` eliminates the contrast space defined by the
thermal well embedding E and well-population projection R. With Q=I-ER and
D=Q M Q, the zero-frequency generator is
``S=R M (E-D^-1 Q M E)``. The optional first resolvent moment gives
``B=I+R M D^-2 Q M E``, ``K=B^-1 S`` and the consistent state embedding
``E-D^-1 Q M E-D^-2 Q M E K``. Matrix-free GMRES solves the fast contrasts;
only well-space matrices are dense. Product rates use the same embedding.
Full reconstructed-mode residuals, conservation and positivity qualify the
approximation. A failed approximation returns no phenomenological rate matrix.

``thermal_network_limit`` constructs R M E for complete intrawell equilibrium.
``multiwell_pressure_limits`` compares this limit with the zero-bath source
problem. A bath that conserves J requires separate limits for each conserved
sector. ``group_conformers`` supplies a finite greedy grouping search under
the original leakage error bound; errors are always assessed against the
original microscopic generator.

Molecular statistics and flux handoffs
----------------------------------------

``MicrocanonicalFlux.from_miller`` transfers the actual cumulative probability
from the resident SCTST owner. A canonical rate is insufficient input. A frozen
Wang--Landau result must report completed measurement without occupation-energy
truncation. Upstream occupation/action convergence remains an upstream gate.

``MicrocanonicalFlux.convolve_spectrum`` calls the existing ROVIB positive
spectral convolution for LAM and rotations. It retains only the intersection
of all populated shifted source domains, so an uncalculated energy tail is
never treated as zero. Repeating an included statistical sector is rejected.
``rates`` requires matching absolute references, statistical sectors and
actual CRP values at the requested grain energies. No implicit grid extension,
energy shift or unresolved-J factor is applied.

Finite-domain rate representations and inverse Laplace transformation
----------------------------------------------------------------------

``fit_arrhenius``, ``fit_plog`` and ``fit_chebyshev`` return domain bounds,
training/independent-validation errors and an explicit qualification status.
Exports require qualified fits. Zero channels remain explicit rather than
being replaced by positive floors. Temperature and pressure extrapolation
require an explicit request. PLOG and Chebyshev conventions follow the
`Cantera rate documentation <https://www.cantera.org/3.1/reference/kinetics/rate-constants.html>`_.
CHEMKIN exports use atm, molar concentrations and cal/mol, with the reaction
order included in the Avogadro conversion.

``arrhenius_flux`` uses the positive fractional integral implied by a supplied
modified Arrhenius expression and grained DOS. Whole-bin integration handles
integrable singular endpoints. FFT bins near cancellation error are recomputed
by positive direct sums within a declared budget; no negative-flux clipping is
used. ``power_law_arrhenius_flux`` provides an exact analytic-DOS inversion for
negative powers when the resulting flux is integrable; every supplied count
must match that declared analytic DOS. Nonrepresentable linear CRPs remain
available logarithmically, and no rounded zero is returned as a closed channel.
Qualified translational temperature factors can be supplied explicitly by the
thermochemical owner.

``qualify_energy_grids`` evaluates a finite predeclared list of grids derived
from the same declared physical source digest. It requires consecutive passing
changes in a named rate/flux and preserves the final result unchanged. Relative
and absolute rate tolerances are explicit. It acquires no molecular points.

Extended stationary precision
--------------------------------

The optional ``master-equation-precision`` dependency enables
``PrecisionRateGraph.stationary``. Positive transfer and sink coefficients
are supplied before diagonal assembly, preferably as decimal strings.
Rebuilding the generator in the working precision preserves small exits that
would be lost beside very fast transfer in a previously rounded double matrix.
Binary mantissa targets of 53, 113 and 237 bits have independent Decimal
controls, including scale ratios of 10^60. The state count and working precision
are bounded; residual and total product flux closure must pass. This bounded
stationary implementation does not certify large extended-precision chemical
eigenmode calculations.

Energy-dependent collision proposals
--------------------------------------

``EnergyDependentExponentialOperator`` uses alpha at the higher-energy endpoint
of each pair, with the same recursive normalization and detailed balance as
TUMME. A general alpha(E) has O(N^2) arithmetic and bounded row-block storage;
constant alpha dispatches to the existing O(N) recursion. Complete finite-domain
tails are retained. Nine independent native TUMME matrices qualify the variable
alpha case. The separate ``tumme_2023`` collision-integral convention is also
available explicitly, with its declared reduced-temperature range checked.
The modern default remains the named Neufeld convention.

Shared XYZIN operation and molecular owners
-------------------------------------------

The suite command ``matrix kinetics master-equation molecule.xyzin`` reads the
``MASTER_EQUATION`` section and atomically replaces only that section with the
identified request and completed result. ``--out result.xyzin`` preserves the
input file. CORE parses/formats the section, checks its scientific identity and
publishes it atomically. Geometry and BASIC, THERMO, KINETICS and other sections
are retained. ``write_request``, ``read_request`` and ``read_result`` expose the
same operation to the other tools. Changing a request removes its old result.
The Python request dictionary and JSON file interface remain compatibility
interfaces to the same numerical path, not separate external program adapters.

``StatisticalInventory.from_windowed_wang_landau`` consumes the existing
TRINITY/SENTINEL converged frozen measurement. Adaptive observations, incomplete
measurements and unknown energy tails are rejected. ``convolve_spectrum`` calls
ROVIB's existing common convolution on completed DVR/LAM/rotation levels and
requires the upstream qualification certificate. Absolute electronic and
zero-point origins and already included sectors remain explicit.

SENTINEL's existing replica-exchange WL owner now accepts ``mode_levels_cm``.
Its existing compiled occupation-energy and increment kernels evaluate the
levels; the existing cutoff certificate establishes positive excitation
increments. The table replaces diagonal quadratic extrapolation while retained
cross X and cubic occupation terms are unchanged. Checkpoint identities contain
the table; non-tabulated checkpoints retain their previous identity. GF/DVR
remain the owners of Gaussian/Morse regularization and numerical levels.

``SpeciesThermochemistry.from_xyzin`` calls the full existing THERMO pipeline
with non-mutating temperature/pressure overrides. It converts the completed
partition to molecule/cm^3 units. ``network_thermochemistry`` combines species
stoichiometry to return log Kc, log Kp, DeltaG, DeltaH and DeltaS on one absolute
energy origin. Kp is dimensionless at the declared standard pressure; Kc carries
the concentration unit to the reaction's change in molecularity. Statistical
sectors and ZPE are not regenerated or inserted a second time.

One-coordinate VTST
--------------------

The current channel model optimizes one supplied reaction coordinate.
``canonical_variational_channel`` calls the existing canonical variational-path
owner with complete transverse and reagent partition densities.
``microcanonical_variational_flux`` uses the shared capture minimum over
supplied surface CRPs before ME assembly. These two minimizations do not
commute with thermal averaging and remain explicitly distinct. A strictly
lower positive endpoint is not a bracketed bottleneck. Quantized plateaus and
closed zero-flux channels are retained. Multidimensional dividing surfaces and
orientation Monte Carlo are outside the current implementation target.

Additional collision and precision qualification
------------------------------------------------

``DensityWeightedExponentialOperator`` adds target-DOS weighting to the
exponential proposal, with upward or downward recursion selected explicitly.
Its complete tails retain O(N) action/storage and the existing signed-log
arithmetic. Infeasible constant-frequency recursions reject by default; the
explicit nontruncating renormalization option records affected grains. The
same native MESS acceptance harness checks these variants and ordinary
recursive normalization.

``reversible_precision_modes`` accepts the existing ``PrecisionRateGraph``
original positive coefficients and reversible equilibrium weights, preferably
as decimal strings. The shifted sparse actions, CG solves, orthogonalization,
Rayleigh--Ritz extraction and final original-rate residuals use the working
arbitrary precision. Binary64 vectors only initialize the iteration. Storage
scales with sparse edges and the bounded vector subspace, not N squared.
Requested precision, original coefficient range, iteration/state budgets and
absolute/relative eigenpair residuals are returned. Near-zero decay rates must
be interpreted using their absolute residuals. TRINITY's existing float64
counted-window solver remains the owner for its original spectral task.

Validation runs independently on Oracle and Mac Studio. A computation is not
partitioned between these machines. External program-format import and
multiple-machine MPI deployment are outside the current project scope.
The scientific ownership audit is in
``master_equation_shared_owners.rst``.
