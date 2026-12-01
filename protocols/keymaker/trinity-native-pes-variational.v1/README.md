# Native ZAFF variational states for vibronic calculations

Protocol: `trinity-native-pes-variational.v1` (alias `native_zaff_variational`).
Owner: TRINITY. Field construction and certification: ARCHITECT/ZAFF.

## What v1 does

It evaluates the complete native PES on a frozen linear Cartesian-modal grid,
solves a local Dirichlet sine-spectral Hamiltonian, projects its initial ground
state onto oscillator shells, and compares independent width, grid and
projection controls. It preserves mixed native terms because the complete
energy callback is sampled; no QFF, polynomial surrogate, or additive bare
quadratic tail is introduced. Frequencies specify the kinetic/projection
units, not an extra harmonic potential. The output state can be embedded by
`embed_variational_states` and consumed by the existing vibronic overlap and
spectator-rate tools.

The v1 scope is **LOCAL_INITIAL_STATE**. It does not compute final high-energy
accepting eigenstates or a total Golden Rule rate. A numerical local-state
certificate is distinct from the upstream physical field certificate.
Nonlinear internal-coordinate paths need a metric-aware solver; v1 explicitly
rejects grids labelled with a different metric/chart.

## Prepare native grids through the general API

```python
from matrix_trinity import (
    NativeCartesianModalPotential, native_modal_displacements_angstrom,
    export_native_modal_grid,
)

# `native_energy` is the full, resident ARCHITECT/ZAFF energy in hartree.
# Include the field's declared nonbonded terms and native mixed corrections.
dx = native_modal_displacements_angstrom(frequencies_cm, mw_mode_rows, masses_amu)
pes = NativeCartesianModalPotential(
    reference_angstrom, dx, native_energy,
    native_energy(reference_angstrom), field_identifier,
)
export_native_modal_grid(
    'grid-L6-n47.npz', pes, frequencies_cm,
    half_width=6., grid_points=47, provenance=producer_provenance,
)
```

The producer provenance must include the field and electronic-state identifiers,
the reference geometry, modal frame and field-certificate SHA256 hashes, the
native functional form, and the explicit flags `full_native_potential=true`,
`bare_quadratic_tail=false`, `polynomial_reexpansion=false`. The field evidence
file is an immutable request input. The consumer checks its hash; it does not
invent a physical certificate from local derivative matching.

Construct at least four cases with independent width, grid and oscillator-shell
variations. Every grid must evaluate the same field in the same frame. The
reference grid is the last case. No failed control is silently omitted.

## Execute on the requested remote host

```sh
matrix-keymaker --explain-protocol trinity-native-pes-variational.v1
matrix-keymaker --native-pes-variational request.json
```

Direct owner entry point:

```sh
python -m matrix_trinity.native_pes_variational request.json
```

Run these commands on the request's `required_host` (normally Oracle). The tool
refuses a hostname mismatch, sets a 128 GiB address-space limit, uses the stated
workers, and checks grid/projection budgets before allocating them. It consumes
precomputed native grids; it never starts QM work implicitly. Additional
energies, gradients or analytic Hessians belong to LINK/GDV with 128 GB per job.

Paths in the request are relative to the request file. Results comprise one NPZ
per control and `result.json`, including the protocol hash and input hashes.
Only a successful complete control set populates `accepted_local_state_files`.
A repeated completed request reuses its evidence after checksum checks. Use a
new output directory for changed requests or input fields.

## Small runnable control

`examples/trinity/native_pes_variational/prepare_diatomic_control.py` creates
actual Cartesian grids using ZAFF's native Morse evaluator for an analytic
bound diatomic. It requires Oracle and acquires no QM energies:

```sh
python examples/trinity/native_pes_variational/prepare_diatomic_control.py run
matrix-keymaker --native-pes-variational run/request.json
```

This is a numerical control, not a validated molecular field. In particular,
proper radial dissociation behavior alone does not rule out spurious compressed
wells in an independently completed local inverse-distance field. Such an
input must be rejected by physical validation or by the local-state controls;
its failure must not be repaired by loosening projection thresholds.

## Recorded analytic control

`examples/trinity/native_pes_variational/qualification` contains the Oracle
request, direct Morse grids, field evidence, projected states and KEYMAKER
report. All four controls pass with unchanged default thresholds. The final
energy is 2092.519416718852 cm-1; the exact analytic Morse ground energy is
2092.519414992923 cm-1. Maximum controlled energy change is 4.0121e-6 cm-1
and maximum squared-overlap loss is 4.65e-11. Replaying the completed request
checks the stored request, field certificate, protocol, grid and state hashes.
These results qualify a one-dimensional analytic numerical control, not a
multidimensional molecular field or the 4-pyrone rate. A partial run can be
restarted with the identical request: unfinished state controls are recomputed
and atomically replaced; already complete reports are reused after hash checks.
