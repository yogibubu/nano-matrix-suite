# Thermal rovibrational observables from acquired fields

Protocol: `trinity-lock-thermal-absorption.v1`.
KEYMAKER action: `prediction_assignment / lock.thermal_rovibrational_absorption`.
Owner: `matrix_rovib.thermal_rovibrational_workflow`.

This protocol consumes saved molecular data. It does not acquire electronic
points, replace calculated populations with measured energies, fit intensities,
or restart a cooling cascade. Its first implementation covers nonlinear
asymmetric tops represented by the contracted LOCK Hamiltonian. It is separate
from the existing LAM workflow `lock-rovibrational-workflow.v1`.

## Scientific chain

1. ORACLE supplies the frozen geometry, isotope masses and electronic provenance.
   SMITH/GF supplies the coordinate representation and mode identities.
2. TRINITY supplies the acquired potential, kinetic metric, dipole derivatives,
   GVPT2 product-state Hamiltonian and coherent transition dipoles on a declared
   retained space. Mixed-group dipoles and metric terms must be transported with
   the potential. Zeros must be physically justified by symmetry or the declared
   approximation; absent derivatives are not inferred from a selected rate table.
3. `prepare_trinity_thermal_bundle` transports assigned-eigenstate moments back
   to the diabatic product basis, at both endpoints, when requested. It calls the
   existing TRINITY-to-LOCK contracted-model handoff and freezes both the
   Hamiltonian and complex vector dipoles with SHA256 hashes. Moments use Debye;
   energies and Coriolis coefficients supplied to the producer use cm^-1.
4. LOCK diagonalizes each complete retained vibrational/rotational block. Its
   reduced E1 operators evaluate P, Q and R branches using the upper and lower
   mixed eigenvectors. Statistical weights must resolve nuclear spin sectors;
   an incompatible Hamiltonian or E1 operator is rejected.
5. Calculated rovibrational energies determine Boltzmann populations and net
   absorption, including stimulated emission. Outputs include vacuum Einstein A
   coefficients (s^-1), integrated absorption (cm/molecule), explicit endpoint
   labels, parent purities and spin weights. The partition sum is over the
   declared finite vibrational/J domain.
6. Requested line or band selectors define thermal area ratios. Window selectors
   sum unresolved lines before forming a ratio. Optional observed ratios give
   residuals without fitting. Comparing a vibrational band integral to a
   rotational peak height is not an allowed interpretation of these outputs.

## Coriolis and the double-counting gate

The producer requires one of two explicitly different approximations:

- `vpt2_alpha`: `B(v) = B0 - sum_i alpha_i v_i`; explicit Coriolis matrices and
  diabatic rotational constants cannot also be supplied. This is a perturbative
  control, especially limited near rotationally induced resonances.
- `explicit`: matched deperturbed rotational constants and Hermitian Coriolis
  matrices are mandatory. Their second-order contribution must have been removed
  from effective alpha constants by the producer. Keeping a full alpha correction
  and adding the same explicit Coriolis interaction is forbidden. Selecting a
  partial interacting manifold also requires a consistent counterterm for its
  virtual contribution and an expansion test; the workflow does not invent one.

Scalar Fermi/Darling-Dennison couplings are copied from the GVPT2 Hamiltonian.
There is no empirical molecule-specific correction in the owner. The physical
choice of retained interactions belongs in the producer's archived specification.
The current native rotor accepts supplied Watson centrifugal distortion; its
vibrational dependence and Herman-Wallis corrections are not generated from a
dipole-only input. A claim of full rovibrational accuracy requires those inputs
and appropriate domain/model checks.

## Automatic, editable model choices

`prepare_automatic_trinity_thermal_bundle` constructs a general fully coupled
linear-metric Coriolis model: direct metric curvature and cubic-force shifts
define the diabatic rotational tensors, while virtual Coriolis corrections
are generated once by LOCK. It introduces no near-degeneracy denominator
cutoff. The retained vibrational space still requires its own expansion test.
`plan_thermal_rovibrational_request` automatically covers all specified
rotational endpoints, or proposes a conservative rigid-rotor Boltzmann
envelope for band calculations. J, tolerances and the explicit model are
editable; the chosen defaults and overrides remain in the request.
The envelope is a starting-domain estimate, not a distorted-rotor or
vibrational convergence proof.

## Request and execution

Resolve the exact protocol through `matrix_core.load_keymaker_protocol_library()`;
the implementation action is `run_thermal_rovibrational_workflow`. An owner request
has the following structure (paths are relative to the request file):

```json
{
  "schema": "matrix.keymaker.thermal_rovibrational_request.v1",
  "bundle": "trinity/bundle.json",
  "outdir": "lock/thermal_300K",
  "temperature_K": 300.0,
  "j_max": 30,
  "population_energy_source": "calculated",
  "allowed_compute_hosts": ["Mac.homenet.telecomitalia.it"],
  "memory_budget_bytes": 2147483648,
  "strength_zero_D2": 1e-18,
  "comparisons": [
    {
      "name": "selected-hot-over-cold",
      "numerator": {"upper_parent": 2, "lower_parent": 1},
      "denominator": {"upper_parent": 1, "lower_parent": 0}
    }
  ]
}
```

The three parent indices above are example bundle indices, not molecular mode
numbers. Exact line selectors additionally accept upper/lower J, Ka and Kc;
frequency-window selectors accept `wavenumber_min_cm` and `wavenumber_max_cm`.
An optional `observed_ratio` belongs to each comparison, and must correspond to
the same selected observable and temperature.

The owner's command-line adapter is:

```sh
python -m matrix_rovib.thermal_rovibrational_workflow --request request.json
```

Run numerical production only on a verified Oracle or MAC-STUDIO host.
The request's host identity is checked before numerical allocations. A
conservative dense-memory estimate is checked against the supplied budget;
the workflow uses one numerical-library thread. Larger systems require a
physically selected interacting manifold or a different qualified solver,
not silent truncation after this gate.

Each complete J block is saved atomically. Restarting at another temperature or
expanding J reuses matching blocks. A change to the frozen bundle or numerical
kernels invalidates the checkpoint identity and requires a different output
directory. No partial block is accepted as complete.

## Qualification and convergence

The tests exercise an independent conventional Einstein-A conversion, P/Q/R
branches, explicit-Coriolis phase invariance, endpoint transformations, frozen
input tampering, host/memory/population gates, protocol resolution and resumed
J expansion. Existing contracted-LOCK interaction tests remain applicable.

The reported top-J thermal population is diagnostic. It does not bound missing
vibrational states or prove line/profile convergence. `thermal_domain_converged`
therefore remains false until independently compared expanded J and vibrational
domains are documented. Ratios can cancel partition sums, but rotational mixing
and unresolved component sums must still be converged. Large parent mixing is
reported rather than converted into a precise unique vibrational assignment.

Molecular qualification is separate from protocol registration. In particular,
the earlier six-mode selected cooling rate table is insufficient by itself to
construct a complete rovibrational dipole matrix, and the naphthalene 50--100 K
thermal inventory is insufficient evidence for a full 300 K spectrum.
