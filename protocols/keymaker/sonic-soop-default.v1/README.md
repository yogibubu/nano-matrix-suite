# Keymaker SONIC/SOOP default protocol v1

This frozen protocol makes selective out-of-plane coordinates (`SOOP`) the
only default out-of-plane primitive representation delivered by MATRIX tools.

ORACLE owns the topology and complete selective displacement pool. SMITH
materializes the complete local SOOP pool at each chemically tricoordinate
centre and constructs ring coordinates as collective combinations of that
pool. Saturated tetracoordinate centres use redundant valence angles and only
retain ring-owned SOOP directions; coordination to a transition-metal centre
does not falsely change a main-group atom's covalent valence. Endocyclic
proper dihedrals are excluded.
For a hypercoordinate atom in a multicentre ring, ORACLE supplies only the
ring-owned SOOP directions required to span that ring's out-of-plane block;
it does not create a full hypercoordinate umbrella pool.

Legacy Gaussian `U` and improper-dihedral `IMPD` records may be read only as
historical input. They must be normalized through the frozen ORACLE contract
before a coordinate definition is delivered to TRINITY, LINK, ARCHITECT,
MORPHEUS, or another scientific consumer. If the contract needed for this
normalization is absent, the operation fails rather than silently retaining a
legacy out-of-plane coordinate.

Keymaker is the sole user-facing route. Every resulting artifact records this
protocol identifier and must pass the rank, SOOP identity, frozen-frame, and
round-trip gates in the installed canonical manifest
`matrix_core/data/keymaker_protocols/sonic-soop-default.v1.json`.
