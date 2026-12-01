# nano-Matrix scientific contract

This contract applies to every scientific tool, backend, workflow and user
interface in nano-Matrix. Package-specific contracts may strengthen these
requirements but may not weaken them.

## Mandatory invariants

1. **Continuity.** Every physical energy, observable, bias, restraint,
   descriptor and parameter interpolation must be continuous in its physical
   inputs. Production derivatives must have the differentiability required by
   their consumer; molecular-dynamics and optimization potentials are at least
   C2 wherever Hessians or stable forces are part of the contract.
2. **Correct asymptotes.** Isolated-fragment, dissociation, long-range,
   short-range and boundary limits must reproduce the declared physical model.
   A numerical accelerator may truncate work only through a smooth,
   error-controlled approximation that preserves the model's limiting
   behaviour.
3. **No topological discontinuities.** Discrete molecular graphs, atom types,
   ring labels, neighbour lists and cluster identities are admissible as
   indexes, reports or acceleration structures. They must not create a
   discontinuous physical energy or observable when geometry changes.
   Energetic topology dependence uses ORACLE/matrix-chem continuous path,
   coordination and bond-order weights.
4. **Single scientific owner.** A tool consumes the resident implementation
   owned by the appropriate nano-Matrix module. It must not copy a potential,
   electrostatic model, confinement law, topology kernel or parameter table.
   Missing reusable operations are added to the owner API first.
5. **Equivalent execution paths.** Python reference, compiled CPU, parallel
   and GPU paths implement the same scientific function within declared
   tolerances. Backend selection may affect performance, never the model.

## Consequences for cutoffs and topology

- A hard cutoff is forbidden for a physical contribution.
- Compact support is allowed only with an explicit smooth switching function
  of sufficient order and a documented error/asymptotic contract.
- A neighbour list may omit a pair only where the corresponding smoothly
  switched contribution is identically zero or below a controlled tolerance.
- Bond formation, dissociation, proton transfer and changing coordination use
  continuous topology fields; frozen/discrete topology is permitted only when
  explicitly part of the requested constrained model and cannot silently
  alter the Hamiltonian.

## Finite surfaces and interfaces

- Surface studies use finite nonperiodic explicit regions. Periodic slabs and
  periodic boundary conditions are outside the nano-Matrix model.
- A solid may be cut only as a frozen, provenance-recorded preparation step.
  The explicit atom set and the explicit/implicit partition cannot change
  during an energy, optimization, sampling, or dynamics evaluation.
- One-sided implicit bulk must be represented by the resident ZAFF
  interfacial reaction-field API. A workflow cannot emulate it with mirrored
  particles, hard walls, or discontinuously selected surface patches.
- Explicit-region electrostatics retains Gaussian-erf charge penetration.
  Surface scans and diffusion paths use continuous Cartesian collective
  variables with the derivative order required by their consumer.

This is the suite-wide parent contract for ORACLE, SMITH, ARCHITECT, ZAFF,
SERAPH, SENTINEL, LINK, MIFUNE, TRINITY, MORPHEUS and all present or future
nano-Matrix tools.
