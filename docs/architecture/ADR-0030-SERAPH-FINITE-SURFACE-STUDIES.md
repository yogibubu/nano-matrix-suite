# ADR-0030: finite NPBC surface studies in SERAPH

## Status

Accepted.

## Context

nano-Matrix uses nonperiodic boundary conditions by design.  Surface chemistry
therefore cannot be represented by an endlessly replicated slab.  A useful
model must retain a chemically explicit finite surface region, represent the
removed solid bulk only on the inward side, and permit adsorption and
diffusion studies without introducing a boundary or topology discontinuity.

ZAFF already owns both the half-ellipsoidal finite surface/interface domain
and the analytic planar interfacial limiting model. SERAPH owns only the
experiment profile and handoff; it must consume those owner APIs rather than
reimplementing boundary physics or site exploration.

## Decision

SERAPH coordinates a `surface-interface` application route.

1. An input solid is projected on a user-supplied outward normal.
2. A requested finite depth is retained explicitly.  Atom selection is a
   frozen, recorded preparation operation and never changes during an energy,
   optimization, sampling, or dynamics calculation.
3. ZAFF supplies the half-ellipsoidal domain used for the finite surface and
   interface. A `PlanarDielectricInterface` remains an optional locally planar
   limiting geometry.
4. The surface owner enumerates deterministic atop, bridge, and other
   registered trial sites or accepts explicit user sites. SENTINEL samples the
   distinct site--pose alternatives; SERAPH only freezes and records their
   handoff.
5. Surface diffusion paths use the quintic smootherstep
   \(6u^5-15u^4+10u^3\), giving a C2 Cartesian interpolation with stationary
   endpoints.  Energies and optimized paths remain the responsibility of ZAFF
   or a provider-neutral electronic backend selected through LINK.
6. Explicit electrostatics uses the resident Gaussian-erf penetration model.
   No physical hard cutoff, periodic image, or geometry-dependent discrete
   topology is introduced.

## Consequences

- Surface preparation is reproducible from the source atom indices, normal,
  depth, dielectric, and exclusion gap recorded in the manifest.
- Adsorption configurations can be optimized independently at L0/L1 or passed
  to GA, MC, or MD.
- Diffusion trajectories are suitable starting paths for constrained scans,
  string methods, or NEB-like optimizers.
- Spatially heterogeneous extensions remain ZAFF owner work; SERAPH must not
  approximate them by discontinuously switching among planar patches.
