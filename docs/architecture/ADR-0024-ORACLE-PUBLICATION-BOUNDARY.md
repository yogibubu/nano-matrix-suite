# ADR-0024: ORACLE publication boundary

Status: accepted.

ORACLE is the MATRIX molecular-perception and primitive-coordinate layer. It
owns geometry import, continuous and discrete topology, fragments,
pseudo-bonds, rings, aromaticity, orientation-covariant symmetry,
threshold-controlled Cartesian projection, continuous sigma/pi/pi-pi bond
indices, effective atomic numbers, synthons, atom classes, redundant primitive
internal coordinates and their Wilson B matrix. It also owns the posterior
L1-to-PL1 geometry correction because that correction acts on the perceived
primitive state.

ORACLE does not fit a force field or select Hessian couplings. SMITH constructs
SONIC coordinates from the frozen ORACLE state; LINK optimizes and scans;
MORPHEUS consumes the stored symmetry; ARCHITECT constructs and evaluates
ZAFF; TRINITY owns multilevel derivative assembly and vibrational treatments.

The executable contract is returned by
`matrix_oracle.oracle_scope_contract()` with schema
`matrix.oracle.scope.v2`. Every complete ORACLE analysis report embeds this
contract. Version 2 makes aromatic assignment and local-ring planarity
projection persistent and assigns ORACLE the all-primitive fragment
differential geometry correction. ORACLE has no force-field adapter, writer or coupling selector:
ARCHITECT is the only code path that constructs and serializes ZAFF.

The stable ORACLE exchange file contains `#SYMMETRY`, `#TOPOLOGY`,
`#AROMATICITY`, `#FRAGMENTS`, `#SYNTHONS`, `#PRIMITIVES` and `#VALIDATION`. Consumers must read
these sections rather than reperceive equivalent information independently.
