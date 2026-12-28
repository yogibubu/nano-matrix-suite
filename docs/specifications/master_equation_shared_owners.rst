Shared scientific owners of the master-equation interface
=========================================================

Scope
-----

The master-equation package owns population transfer, microscopic channel
assembly and numerical qualification. Molecular spectra, force fields,
regularizers, nuclear coordinates and ordinary thermochemistry retain their
existing owners. The interfaces below call those implementations directly.

.. list-table:: Ownership and reuse audit
   :header-rows: 1

   * - Component
     - Existing owner used
     - ME responsibility
   * - XYZIN section parsing and formatting
     - CORE sectioned_xyz and sections
     - MASTER_EQUATION request/result section and schema validation.
   * - Atomic writes and scientific identities
     - CORE atomic_io and content_cache
     - Request provenance and per-condition checkpoint keys.
   * - Translational, rotational and internal thermochemistry
     - THERMO thermo_pipeline
     - Convert the completed partition to number-density units and combine reaction stoichiometry.
   * - Temperature and pressure choices
     - THERMO thermo_pipeline, optional overrides
     - Request a condition without changing the molecular BASIC section.
   * - Gaussian/Morse potential regularization
     - GF regularization, via DVR regularized_modes
     - Consume the resulting qualified level table; no ME potential regularizer.
   * - HDCPT2 energies and resonance treatment
     - TRINITY hdc_polynomial and its existing force-field owners
     - Preserve the specified occupation model and absolute ground origin.
   * - Parallel, frozen-bias Wang--Landau
     - SENTINEL quantum_rewl and compiled _quantum_rewl_cpu; TRINITY thermochemical adapter
     - Check completed measurement and domain status before transferring counts.
   * - Tabulated regularized diagonal energies in frozen WL
     - Extension of the existing SENTINEL owner and its existing _energy/_increment kernels
     - No second sampler or second occupation-domain certificate.
   * - Periodic DVR levels
     - DVR msr and existing DVR workflows
     - Consume qualified levels and their explicit zero-point energy.
   * - SAM/LAM/rotation convolution and canonical moments
     - ROVIB statistical_convolution
     - Track already included sectors and transfer the bin-count convention.
   * - Canonical one-coordinate VTST
     - KINETICS variational_path.canonical_variational_path_flux
     - Supply complete absolute partition densities and concentration units.
   * - Microcanonical one-coordinate bottleneck
     - Shared KINETICS capture.minimize_supplied_microcanonical_flux
     - Apply the same minimum to complete supplied surface CRPs.
   * - Miller transmission and SCT continuation
     - Existing KINETICS advanced_tunneling and TRINITY transition_state owners
     - Transfer microcanonical output; canonical rates are never substituted for CRPs.
   * - Classical RRKM and quantum microcanonical rates
     - KINETICS rates.microcanonical_log_rate_from_bin_counts
     - Validate grain and sector contracts; the N(E)/rho(E) formula has one owner.
   * - Collision frequencies
     - Existing KINETICS rates.hard_sphere_collision_rate
     - Bath composition and explicitly selected collision-kernel conventions.

New numerical capabilities
--------------------------

Density-weighted collision recursion has no existing equivalent elsewhere in
the repository. It extends the ME collision family and reuses its signed-log
arithmetic. Native MESS comparison remains the independent acceptance test.

TRINITY's vibronic_inverse_iteration already supplies recycled shifted
iteration in float64/complex128 with independently counted energy windows.
Its NumPy/SciPy orthogonalization and factors do not preserve arbitrary
precision. The ME precision-mode implementation is therefore a new arithmetic
backend on original positive rates, rather than a promoted rounded generator.
It reuses the existing PrecisionRateGraph input contract, SciPy for initial
vectors only and mpmath for working-precision arithmetic. Its chemical
rate-list operator is separate from a vibronic Hamiltonian. Residual tests and
resource budgets qualify each returned result; this is not a replacement for
TRINITY's existing float64 spectral-window machinery.

The inverse-power capture calculator is an independent analytic validation
limit in explicit SI units. The older Gorin compatibility calculator retains
its distinct historical rates.f convention; substituting it without a unit
and formula conversion would not constitute equivalent reuse.

Changes found by the audit
-------------------------

The draft duplicate assembly of thermochemical contributions was removed in
favor of THERMO's complete pipeline. The common bin-count rate formula
was extracted into the existing KINETICS rates owner and is called by both
classical RRKM and ME quantum-CRP conversion. The microcanonical surface-minimum logic
was consolidated into the existing capture owner. Request hashes, section
formatting and atomic publication use CORE. The ME spectral adapter selects
ROVIB's existing positive-direct convolution, through an optional argument to
the existing levels wrapper, so empty bins below a shifted ground remain zero.
The wrapper's default FFT mode for other tools is unchanged. No new electronic or angular
acquisition is triggered by these interfaces. No new HDCPT2, regularizer, DVR,
Wang--Landau sampler or statistical convolution is implemented in the ME package.
