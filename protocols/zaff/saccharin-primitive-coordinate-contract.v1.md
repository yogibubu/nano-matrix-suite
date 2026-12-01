# Saccharin ZAFF primitive-coordinate contract v1

This is the primitive internal-coordinate definition for the saccharin ZAFF fit. It is the source definition for the force field; SONIC coordinates are derived later and are not used to define fitted parameters.

## Definition

The frozen PPCS2 topology contains 18 covalent bonds and the rings `(1,2,13,12,16)` and `(1,2,3,4,5,6)`, using one-based atom indices.

* Every covalent bond is one distance primitive `R(i,j)`.
* Every unordered pair of covalent neighbours of a centre is one valence angle `A(i,j,k)`, with the centre in the middle.
* For every tricoordinate centre `X` and each neighbour `M`, one `SOOP(X;M|P,Q)` is added. `P` and `Q` are the other two neighbours of `X`; only `M` is displaced normal to `(X,P,Q)`. Thus each tricoordinate centre contributes exactly three SOOP coordinates.
* Tetracoordinate centres contribute no SOOP coordinates. Their redundant local valence angles are retained; for sulfur this means all six neighbour-pair angles.
* Proper dihedrals are admitted only when their central bond is exocyclic. Endocyclic dihedrals are never introduced.

Ring coordinates are generated as combinations of this redundant local pool and are not added as independent ring torsions.

## Saccharin instance

| primitive family | count | selection |
|---|---:|---|
| stretches `R` | 18 | all covalent bonds |
| valence angles `A` | 30 | all local neighbour pairs |
| SOOP | 24 | 3 for centres 1, 2, 3, 4, 5, 6, 12, 16 |
| tetracoordinate SOOP | 0 | centre 13 (S), excluded |
| endocyclic dihedrals | 0 | excluded |
| exocyclic proper dihedrals | 0 | no non-terminal four-atom torsion remains |
| **total** | **72** | before rank reduction |

The 24 SOOP records are frozen Cartesian displacement primitives, not Gaussian-style improper coordinates.

## Fitting sequence

The MP2/def2-TZVP Hessian is projected onto this primitive pool at the MP2 geometry. Analytical electrostatic and van der Waals Hessian contributions are subtracted first. Diagonal ZAFF terms are fitted before the minimum necessary off-diagonal terms are released.

The fitted force constants and functional-shape parameters remain fixed when transferring the field to PPCS2. Only equilibrium parameters (`r0`, `theta0` and corresponding equilibrium coordinates) are adjusted so that the total ZAFF gradient vanishes at PPCS2. No force constant, exponent or other curvature parameter is changed in this stationarity step.

