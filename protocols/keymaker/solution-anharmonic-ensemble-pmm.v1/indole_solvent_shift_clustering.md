# Indole: compact local-hydration references for electronic solvent shifts

Use the existing KEYMAKER `prepare` coordinator and CYPHER distance-threshold grouping. This application uses a user-approved budget of five to seven groups from the completed four-replica production ensemble; six groups were obtained. The underlying registered protocol is unchanged.

Use six nearest water-oxygen distances for each indole atom, preserving separate N–H hydrogen-bond counts (H···O ≤ 2.5 Å; angle ≥ 135°). Increase the native automatic descriptor threshold and bracket/bisect to the requested group count. Select the sampled member nearest each descriptor centroid and use its membership fraction as the weight. No electronic energies enter grouping.

Use a common quantum-water count for all representatives. Take the maximum first-shell count at oxygen distance ≤ 3.5 Å to any indole heavy atom across the selected representatives, then select that many nearest whole waters in every representative. Here the common count is 15: each quantum region contains 61 atoms and retains its complete original first shell. This selection follows clustering: quantum-water counts do not subdivide groups. Export the remaining bath as native TIP3P-FB charges, excluding every quantum water. These exports prepare electronic solvent-shift points, not a common quantum basis for within-group perturbative fluctuations.

The reproducible application, populations, figure and independent checks are in [the research record](../../../docs/research/mr_pbe/indole_explicit_solvent/clusters_20261224/README.md). Production electronic calculations require the matched-model settings and state-identity checks recorded with those references.
