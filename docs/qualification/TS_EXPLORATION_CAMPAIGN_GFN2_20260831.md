# GFN2-xTB transition-state exploration campaign

This qualification snapshot records the accepted scientific results frozen in
`matrix_chem/data/ts_exploration_qualified_baseline_v1.json`.  The method is
defined in `docs/science/TS_PRELIMINARY_EXPLORATION_PROTOCOL.md`, and the case
definitions are in `matrix_chem/data/ts_exploration_campaign_v1.json`.

Acceptance requires two exact index-zero endpoint minima, a converged standard
transition-state exploitation, an exact final Hessian of index one, and a
bidirectional IRC assigned to the two declared minima with aligned RMSD no
larger than 0.075 angstrom.  Reciprocal and multistep paths are classified from
explicit path-decomposition evidence rather than counted as duplicate direct
reactions.

| Case | Completed/attempted tier | TS iterations | Exact index | IRC | Classification |
|---|---:|---:|---:|---:|---|
| A01 | 2/2 | 4 | 1 | yes | QUALIFIED |
| A02 | 2/2 | 34 | 1 | yes | QUALIFIED |
| A03 | 0/1 | 28, 4 | 1, 1 | yes | QUALIFIED_MULTISTEP_PATH |
| A04 | 0/0 | 28 | 1 | reciprocal | QUALIFIED_BY_RECIPROCAL_PATH |
| A07 | 0/0 | 13 | 1 | yes | QUALIFIED |
| A09 | 0/0 | 16 | 1 | yes | QUALIFIED |
| A11 | --/3 | 48 | 1 | yes | QUALIFIED |

## Accepted path details

- A01 validates atom transfer after Tier 2 exploration.
- A02 validates fragment transfer after Tier 2 exploration.  Its exact
  index-one saddle converged in 34 exploitation iterations.  The protected IRC
  continuation reached the declared minima after three regular continuation
  segments, with final assigned RMSDs of 0.074270 and 0.072786 angstrom; no
  step, tolerance, atom order, target, or per-segment bound was changed.
- A03/A04 is one reciprocal multistep connection, not two direct reactions.
  The common ring saddle (28 iterations) connects bicyclobutane and
  s-gauche-butadiene; a distinct torsional saddle (4 iterations) connects the
  intermediate and trans-1,3-butadiene.
- A07 validates bimolecular substitution from Tier 0.
- A09 validates a topology-preserving conformational transition from Tier 0.
- A11 validates non-covalent donor/acceptor reorientation with the Tier 3
  complete-string route.

Only these qualified paths belong to the frozen scientific baseline.
