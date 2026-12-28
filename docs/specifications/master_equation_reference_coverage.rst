Functional coverage relative to MESS and TUMME
==============================================

Acceptance contract
-------------------

The current target is the selected scientific capability set below. On
1 November 2026 the user excluded external-format import and cross-machine
execution, and deferred multidimensional variational capture and orientation
Monte Carlo. One-coordinate VTST is the present barrierless-channel model.
A capability is complete only after an end-to-end acceptance case passes at
identical physical conventions. Existing shared statistical, vibrational,
rotational and thermochemical owners supply their quantities through the same
state/flux contracts; their presence alone does not certify the ME connection.

The reference sources are MESS revision
``9aae7eb92867110d4c99e7894782aa3ee9fe7578``
(https://github.com/Auto-Mech/MESS) and TUMME 2023
(https://doi.org/10.5281/zenodo.7943284).
``audit_reference_coverage.py`` records all declared input keywords, source
locations and hashes. This inventory is a review index, not a parity claim.
Every declaration starts unreviewed; semantic equivalence requires evidence.

Accuracy, positivity, conservation, detailed balance, memory and elapsed time
are separate acceptance criteria. Performance results specify their problem,
precision, hardware, thread budget, included operations and repetitions.
The availability of an approximate reference model does not authorize changing
physical parameters to improve agreement with a reference rate.

Coverage and implementation dependencies
----------------------------------------

.. list-table:: Current coverage by scientific function
   :header-rows: 1
   :widths: 28 22 50

   * - Function
     - Current status
     - Owner and acceptance evidence or remaining work
   * - Reversible multiwell networks and shared CRP
     - Numerically qualified
     - Shared kinetics core; TUMME/MESS one- and two-well comparisons.
   * - Absolute association, reverse dissociation and branching
     - Core qualified
     - Shared state/flux contract; complete molecular capture inputs remain separate.
   * - Named unimolecular product channels
     - Numerically qualified
     - Stationary fluxes and channel-resolved chemical-mode coefficients.
   * - Canonical normalization of finite-grain coefficients
     - Numerically qualified
     - Supplied canonical well partition functions; independent MESS comparison.
   * - Zero-pressure and high-pressure limits
     - Multiwell thermal and zero-bath limits qualified
     - Complete intrawell equilibration is explicit; independent full-generator approach to the limit is tested.
   * - Fixed-J and coupled E,J dynamics
     - Core qualified
     - Separate E and J bath jumps; supplied correlated thermal pairs.
   * - Bath mixtures and composition
     - Core qualified
     - Additive bath operators and explicit mole fractions.
   * - Hard-sphere and Lennard-Jones collision frequencies
     - Core implemented and tested
     - Explicit providers and mixing rules; reference legacy units audited.
   * - Exponential-down normalization choices
     - Two conventions qualified
     - Global bin-integrated and default MESS pair normalization, both O(N).
   * - Multiexponential, energy-dependent and recursive collision conventions
     - Mixture and up/down recursions qualified against MESS
     - Joint normalization, complete tails and explicit nontruncating renormalization. Nine energy-dependent native TUMME matrices and its separate collision integral also qualified; DOS-weighted upward/downward recursion now has twelve native MESS acceptance cases.
   * - Supplied arbitrary reversible collision matrices
     - Core qualified
     - Thermal-pair interface with detailed-balance validation.
   * - Continuous distributions, pressure grids and energy-domain convergence
     - Bounded supplied-grid convergence qualified
     - Predeclared candidates, common physical source digest, explicit absolute/relative rate tolerances; no new electronic acquisition.
   * - Direct chemical eigenmodes and product rates
     - Numerically qualified
     - Selected eigensolution, timescale-gap/residual/positivity checks.
   * - Other reference reduction algorithms
     - Low-eigenvalue equivalence qualified
     - Six independent MESS cases; optional first resolvent moment reduces full-state modal error. Other reference-specific reductions remain to review.
   * - Well grouping and conformers
     - Bounded automatic and supplied grouping qualified
     - Every merge is assessed against the original generator. This does not reproduce the separate MESS partition-selection policy.
   * - Sparse time evolution and integrated products
     - Core qualified
     - Taylor and stiff reversible rational propagation, independent sink accumulators, constant injection and resolved counters; high-frequency limits through 10^18 s-1 and independent dense multiwell exponentials.
   * - Hot-state and microcanonical initial distributions
     - Named preparation qualified
     - Canonical, finite-window microcanonical, supplied populations and J selections; analytic trajectories.
   * - Stabilization and prompt reaction probabilities
     - Common observables qualified
     - Finite-time bound populations are separate from eventual absorption; mean residence and source-grain product counters.
   * - Pseudo-first-order reservoir reactions
     - Fixed-concentration reversible adapter qualified
     - Same capture/reverse CRP, specified reagent concentrations and absolute thermochemical reference; finite depletion remains an outer concentration problem.
   * - Energy-resolved product distributions
     - Source-grain distributions qualified
     - Explicit supplied product-bin allocation preserves total flux. The producer retains responsibility for product-state dynamics.
   * - Thermal and nonthermal radiation
     - ME connection qualified
     - Actual TRINITY GVPT2/cascade comparison, Einstein blackbody balance, stimulated and nonthermal terms; resolved-level counts remain distinct from DOS grains.
   * - DOS, cumulative states and partition functions
     - Shared owners available
     - ROVIB, GF, TRINITY and THERMO; further reference model adapters and tests needed.
   * - Anharmonic SAM, local LAM and rotational convolution
     - Shared-owner integration qualified numerically
     - Frozen WL, existing regularized DVR level tables and shared SAM/LAM/rotation convolution; a real molecular input set still requires its own accuracy qualification.
   * - Electronic levels, spin, symmetry and multistructural weights
     - State contract available
     - Factors must be counted once; automatic reference-model imports need qualification.
   * - VTST/SCT, SCTST and their continuation
     - Existing kinetics owners
     - Actual Miller flux handoff plus resident positive LAM/rotation convolution qualified; reference/sectors/source-support checks. Complete molecular WL/SCT continuation handoffs still require acceptance cases.
   * - Inverse Laplace transformation of canonical rates
     - Positive fractional-integral model qualified
     - Exact bin integrals including fractional exponents and FFT cancellation repair; independent analytic canonical reconstruction. Negative Arrhenius powers are also qualified for explicitly verified analytic power-law DOS.
   * - Barrierless capture and loose transition states
     - One-coordinate VTST and analytic limits
     - Shared canonical path owner and microcanonical surface minimum; multifaceted/orientation-resolved VRC is deferred by user instruction.
   * - Thermochemical output and equilibrium constants
     - Shared THERMO pipeline and network adapter qualified
     - Common absolute origin, number-density standard state, Kc/Kp and DeltaG/H/S; molecular input convergence remains separate.
   * - Rate representations and downstream mechanism export
     - Finite-domain representations qualified
     - Arrhenius/PLOG/Chebyshev, independent validation points, strict positive channels, CHEMKIN molar-unit conversion. Broader reference input import is separate.
   * - Double, quadruple and octuple precision
     - Double, extended stationary and selected sparse precision modes
     - Original positive coefficients, 53/113/237 requested bits, independent Decimal and finite-chain controls. Explicit state/subspace/iteration limits and original-rate residuals apply.
   * - Process, shared-memory and distributed execution
     - Process grids, condition restart and native MPI qualified
     - Real two/four MPI ranks on Mac Studio; deterministic rows, CPU budgets and preserved checkpoints. Validation now runs separately on Oracle and Mac Studio; cross-machine execution is excluded.
   * - Accelerator execution
     - To assess against pinned build options
     - Optional reference accelerators require equivalent hardware and independent qualification.
   * - External input and output formats
     - Shared XYZIN interface
     - MASTER_EQUATION section and common suite command; external program-format adapters are excluded from the current scope.
   * - Auxiliary molecular statistics and symmetry calculations
     - Shared owners available
     - Map every auxiliary executable to existing molecular tools before adding duplicate functionality.

Remaining molecular qualification
---------------------------------

Complete the OH + CH3OH molecular input set and validate its pressure-dependent
rates using the shared statistical and flux owners. Preserve the independent
reference cases as regression fixtures. No external-format import, cross-host
execution or multidimensional VRC work is required by the current scope.

Full MESS/TUMME parity is not a claim of the selected-scope implementation.
The scientific ownership and reuse review is in
``master_equation_shared_owners.rst``; independent host tests are in the report
``shared_owners.rst``.
