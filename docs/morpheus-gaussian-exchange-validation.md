# Gaussian exchange and ESALC frame qualification

The L9999 JSON export carries calculated resonance-free isotope DeltaVib only;
measured constants remain an external input. The adapter verifies its schema,
units, principal axes, sign, isotope labels and atom-ordered isotope masses.
Electronic rotational corrections retain independent provenance.

Existing owners reused:

- `matrix_gaussian.normal_field_gauge.align_gaussian_normal_field` resolves
  source-mode phases and permutations from printed inertia derivatives and
  archived displacement/Hessian evidence. Printed x,y,z inertia anchors are
  explicitly permuted into principal a,b,c before comparison.
- `matrix_morpheus.cubic_corrections` reuses that gauge owner before the full
  cubic isotope transform; no force component is discarded.
- ORACLE's existing canonical geometry producer supplies the frame of SMITH's
  frozen reference vectors, including SOOP and fragment vectors. The ESALC fit
  now evaluates and realizes those coordinates in the same frame after both
  initial input and restart.
- LINK's existing hybrid and nonlinear coordinate realizations remain the
  numerical owners. MORPHEUS requests a 1e-12 internal residual tolerance,
  instead of their general optimization default, for the small final fit steps.

Qualification on Linux x86_64 (remote compute host):

- 12 Gaussian-exchange tests passed: raw/wrapped JSON, preservation of observed
  data/weights/electronic terms, and rejection of incompatible/multiple exports.
- H2CO six-isotope ESALC regression passed: orientation plus translation,
  checkpoint restart, exact planar rank three, and agreement with the existing
  independent symmetry-Cartesian fit (pair distances within 2e-7 angstrom).
- 23 principal beta/octic kernel tests passed, including symmetric and linear
  branches and the independent linear Aliev identity.

Native Gaussian L9999 exports and ReadHarm frequency-only substitution were
verified separately with the saved TFE checkpoint. Normal-mode vectors remained
bitwise identical. These are interface and numerical consistency checks;
experimental predictive accuracy is assessed separately in the manuscript.
