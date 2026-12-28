Keck--Klippenstein geometric trajectory protocol, version 1
========================================================

Scientific identifier: ``vrc-keck-klippenstein.v1``.
Authority: Klippenstein, Georgievskii and Harding, Proc. Combust. Inst.
29 (2002), 1229--1236, DOI 10.1016/S1540-7489(02)80152-3,
Theory section D (Trajectory Simulations).

The specification is protocol.json. Its canonical JSON SHA-256 is recorded
in LOCK.json. The OH + methanol application is a separate, fixed request.
A changed scientific meaning or changed production parameter requires a new
identifier, a new lock, and explicit user authorization. An execution may
never rewrite an existing lock or silently accept changed input bytes.

Scientific procedure
--------------------

1. Use the specified rigid fragment geometries, masses, electronic PES and
   common energy reference throughout statistical integration and dynamics.
2. Optimize the canonical positive flux with undisplaced reacting-atom
   pivots (d = 0), independently at each requested temperature. Freeze the
   selected launch surface before drawing the trajectory ensemble. For
   CH3 + H, d = 0 places the methyl pivot on C.
3. Draw incoming phase-space points with their contribution to the one-way
   canonical positive flux, using the existing canonical_recrossing sampler.
   Reverse all momenta to obtain the partner branch at the same geometry.
4. The forward branch is reactive only if it reaches the declared inner
   geometric boundary before recrossing the complete launch surface.
5. The reversed branch is reactive only if it reaches the declared outer
   geometric boundary before the inner boundary. The pair indicator is one
   exactly when both conditions hold, and zero when either fails.
6. Multiply the mean pair indicator by the launch-surface one-way flux.
   Divide this dynamical rate by the best tested E,J-resolved VRC rate,
   including radius and pivot optimization on the same Hamiltonian.
   The no-recrossing reference for this ratio is one. The absolute-speed to
   one-way factor of one half is included once in the launch flux.

The CH3 + H reference application uses r(CH) = 2.8 bohr for the inner
boundary and r(CH) = 15 bohr for the outer boundary, with 10,000 trajectories
per reported result. These numerical CH distances are specific to CH3 + H.
The OH + methanol distance choices are declared explicitly in its separate
application request and are not represented as the published CH distances.

Exclusions enforced by this protocol
-----------------------------------

The reactive indicator has no binding-energy threshold, distance-signature
neighborhood of a minimum, residence-time requirement, imaginary-potential
strength, committor fit or final-quarter flux-side average. Potential energy
is used for Hamiltonian propagation and numerical conservation checks only.
Geometric containment is certified before execution; it is not an extra
per-frame filter in the indicator.

Execution and immutable evidence
-------------------------------

BANE owns sampling, surface geometry, the binary Keck indicator, weights and
analysis. MIFUNE owns propagation, its existing velocity-Verlet collision
guard, accepted physical states and restart serialization. Existing completed
paths remain immutable. A compatible new classification replays saved frames;
only genuinely unresolved branches continue from their last saved states.
Different launch surfaces cannot reuse a differently distributed launch pool.

A sealed run binds protocol and application digests, exact PES and
qualification bytes, molecule/coordinate/mass records, launch surfaces,
independent launch-flux normalization, the resolved VRC denominator, initial
phase-space states, RNG streams and numerical owner digests. Checkpoint
continuation requires matching physical and numerical identities. Every
original pair retains its weight; unfinished indicators remain in [0,1].

The fixed sample size, propagation schedule, error budgets and boundary
controls are declared before classification. Statistical and geometric-boundary
acceptance are separate gates. Failure of either gate is reported as failure;
the request is not retuned to obtain an expected transmission coefficient.
