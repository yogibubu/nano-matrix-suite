# SERAPH intermolecular protocol (ZAFF-fast hand-off)

This is the production protocol for rigid-fragment intermolecular searches.

1. Define the rigid monomer geometry and the common charge/synton library.
2. Run the SENTINEL multi-seed GA with ZAFF-fast, retaining the complete
   feasible Pareto archive (including H-bond, H-bond-pi and XB descriptors).
3. Use CYPHER on the pooled, composition-resolved archives. Equivalent solvent
   permutations are canonicalized; one medoid and the required Pareto
   extrema are retained per family. No energy-only family pruning is used.
4. Select the composition mode explicitly. ``overall`` samples the requested
   composition simultaneously (the production default); ``incremental`` runs
   the ordered 1..N composition scan and is used only when the dependence on
   solvent count is itself a scientific result. The two modes have separate
   manifests and must never be pooled as if they were the same campaign.
5. Apply the rigid ZAFF-fast optimization to CYPHER medoids and stop there for
   the present intermolecular campaign. QM/L0 and later levels are separate,
   explicitly requested hand-offs and are not launched by this campaign.
6. Report seed-wise termination, final deviations, family counts, medoids and
   the composition mode in the manifest.

The protocol is composition-driven and is valid for pure or mixed solvents.
For mixed solvents, all chemically distinct assignments are sampled; soft
basicity/acidity priors may guide the Pareto ranking but never remove an
orientation or a donor/acceptor chain a priori.
