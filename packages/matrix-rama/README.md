# RAMA

**Reaction-path Analysis and Mapping Architecture**.

RAMA owns reaction hypotheses and the sampler-neutral reaction-path ensemble,
starting from an existing ensemble of stationary minima rather than a single
reactant/product pair.
It deliberately reuses existing MATRIX owners:

- SMITH provides SONIC coordinate contracts;
- SENTINEL provides genetic selection and point scheduling;
- LINK realizes geometries, evaluates E/G/H and certifies TS/IRC;
- CYPHER performs ensemble clustering and reduction.

The adapters `build_sentinel_request` and `run_sentinel_cycle` use the frozen
LINK--SENTINEL v1 envelope and delegate population evolution to SENTINEL's
canonical driver. `publish_link_transition_state` delegates Hessian/IRC
validation and handoff creation to LINK, adding only RAMA path provenance.
No genetic algorithm, geometry realization, or TS certification is duplicated.

`ReactionMinimum`, `candidate_minimum_pairs` and `union_sonic_contracts` form
the multi-minimum entry point. The edge generator only ranks an initial
population; SENTINEL still owns evolutionary selection and restart state.

Before any connection network or IRC job, production runs must call
`verify_basin_equivalence`. It compares aligned geometries and explicitly
allowed atom permutations, records the equivalence classes, and schedules IRC
only for class representatives. The resulting
`matrix.rama.basin_equivalence.v1` record is part of run provenance; an
unverified basin set is not eligible for TS deduplication or production
handoff.

For torsion-only first-pass connection searches, `refine_torsional_string`
provides a sampler-neutral string refinement. It accepts an `(n_images,
n_torsions)` path and an evaluator returning `(energy, dE/dq)` in radians,
keeps both endpoint basins fixed, projects the force normal to the string,
and uniformly reparameterizes the interior images (using wrapped angular
distances for periodic dihedrals). The resulting path can be passed to LINK
for full-coordinate TS refinement and certification; no existing tool
contracts or ownership are changed.

`write_connection_network_figure` is the generic publication renderer for any
RAMA network. It assigns the editorial names `M1 ... Mn` strictly by increasing
minimum energy and never exposes archive or seed identifiers in the figure.
Those identifiers remain available in the JSON sidecar. Certified
one-imaginary-frequency transition states are drawn as squares on solid paths;
provisional candidates are squares on short-dashed paths and formal
connections without a located saddle are pale dashed lines.

The torsion values and their system-specific labels are supplied through
`minimum_torsions_deg` and `minimum_torsion_labels` (or the equivalent ensemble
metadata). They are placed in a separate table, preventing labels from covering
minimum or TS symbols. RAMA does not hard-code molecule-specific coordinate
names or a fixed number of torsions.

Each `TorsionProfile` records the central bond order and the substituent counts
on its two central atoms. Stiffness is derived from bond order, while
periodicity is derived independently from substitution (with explicit
overrides available for exceptional chemistry). Figure columns for stiff
torsions are bold; soft torsions remain normal. Distinct wells of any stiff
torsion define disconnected low-energy network families and are never proposed
as low-energy TS pairs.

Within each stiff family, `required_low_energy_connections` audits the confirmed
TS graph. If it is disconnected, RAMA constructs the minimum spanning set of
missing searches using wrapped distances in the soft torsions only. These edges
are shown as required searches and the sidecar reports
`low_energy_network_complete: false` until every minimum is connected to its
family by certified one-imaginary-frequency TSs.

All displayed minimum and TS energies use one unambiguous zero: the absolute PES
minimum (`M1`). Local barriers relative to an endpoint are retained only as
derived values in the JSON sidecar.

### Immutable production protocol: torsional networks v1

The following rules are **MUST** requirements of
`matrix.rama.torsion_sequence.v1` and are validated before finalization:

1. Dihedrals are ordered along a continuous terminal-to-terminal atom path.
   Consecutive definitions `(a,b,c,d)` and `(b,c,d,e)` must share exactly the
   three path atoms; primitive-coordinate or archive order is forbidden.
2. Figure labels, torsion values and `TorsionProfile` entries use that same
   continuous order. For glycine this is HNCC, NCCO, CCOH along
   H–N–Cα–C–O–H.
3. `M1 ... Mn` are assigned strictly by increasing energy and every displayed
   minimum or TS energy is relative to the absolute PES minimum `M1`.
4. Soft/stiff classification derives from the central bond order. Periodicity
   derives independently from the substituent counts; it is never hard-coded
   from stiffness.
5. Values of all stiff torsions are bold and values of all soft torsions use
   normal weight.
6. Different wells of a stiff torsion are distinct low-energy components and
   are not submitted as low-energy TS pairs.
7. Within each stiff family, every minimum must belong to one connected graph
   of certified one-imaginary-frequency TSs. RAMA schedules the minimum set of
   missing soft-coordinate searches and cannot report the network complete
   while any such edge remains unresolved.

Every completed search must call `write_connection_network_bundle`, or the CLI
equivalent `matrix-rama finalize-search ensemble.json output-directory`. This
writes the same deterministic network as PNG, PDF and SVG, together with
machine-readable sidecars containing the internal-ID-to-`M<n>` mapping, energy
ranking, torsions, connection certification states and plot positions.

For unresolved basin pairs, the production fallback is a two-stage SONIC
search: scan only soft coordinates with a significant endpoint difference,
freeze the coordinate at the path maximum, optimize only the stiff SONIC
coordinates, compute the complete Hessian, and then launch the full-coordinate
TS optimization with `calcfc`. Existing one-imaginary-frequency TS results are
preserved and never replaced by this fallback.
