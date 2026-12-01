# ADR-0012: Network-Ready TST And RRKM Kinetics

## Status

Accepted.

## Context

MATRIX provides the vibrational and rovibrational density and number of states
needed by statistical kinetics, together with collision/capture and
nonadiabatic TST formulas. The kinetics layer must support a validated
single unimolecular reaction without choosing a representation that later has
to be discarded for multiple wells and channels.

## Decision

`matrix-kinetics` consumes the normalized reactant and transition-state DOS.
The transition-state DOS excludes its reaction-coordinate imaginary mode.
Barriers are zero-point-referenced energies, in cm-1, relative to the reactant
well minimum.

The canonical rate is

```text
k_TST(T) = g kappa(T) (kB T / h) [Q_TS(T) / Q_R(T)] exp[-hc E0 / (kB T)]
```

and the microcanonical rate is

```text
k_RRKM(E) = g N_TS(E - E0) / [h rho_R(E)].
```

The implementation evaluates the latter in log-space. For DOS expressed per
cm-1 this becomes `c N_TS/rho_R`; binned state counts therefore carry the
reactant bin width explicitly. Reactant and transition-state DOS must share the
same energy zero and grain, also required by an energy-grained master equation.
A Boltzmann average of `k(E)` is tested against
the canonical TST result as the energy bin tends to zero.

Wigner tunnelling is available for canonical TST when one imaginary frequency
is present. It is not silently applied to the microcanonical RRKM curve.

## Network contract

Even a single reaction is stored as `matrix.kinetics.network.v1`:

- species are nodes with IDs, roles, zero energies, xyzin files and DOS files;
- reaction channels are directed edges with reactant, product, transition
  state, forward/reverse barriers, reaction-path degeneracy and transmission
  model;
- `#KINETICS` stores the active result and points to the network manifest and
  RRKM table.

Adding wells and channels therefore extends the manifest arrays. It does not
change TST/RRKM inputs or section ownership.

## Deferred master-equation layer

The current scope is isolated unimolecular canonical TST and microcanonical
RRKM. A later master-equation solver will add energy-grained populations,
collision frequencies, bath-gas conditions, an energy-transfer kernel such as
exponential-down, detailed-balance reverse channels and phenomenological rate
extraction. Those objects will consume the existing network, species DOS and
channel `k(E)` rather than recomputing them.

## Additional channel models

The capture and collision models are exposed independently from unimolecular
RRKM: `hard_sphere_collision_rate`, `gorin_capture_rate` and
`nonadiabatic_tst_rate`. Network reaction records carry `channel_model`,
`rate_unit` and `model_parameters`, allowing these boundary/capture channels
to coexist with later pressure-dependent well-to-well channels. The
`matrix-reference` collision convention is explicitly tagged because its
expression mixes a cm2 cross section with an m/s velocity and contains an
extra `exp(1/2)` multiplier; `standard` provides the dimensionally consistent
collision result.
