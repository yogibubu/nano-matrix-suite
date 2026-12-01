# ORACLE 0.1.0rc8 release candidate

ORACLE 0.1.0rc8 aligns the standalone continuous-perception distribution with
the integrated MATRIX package architecture. `VERSION` is the common release
source for ORACLE, its required MATRIX components and the generated release
manifest.

## Public scope

- continuous topology, symmetry, rings, fragments and synthon perception;
- redundant primitive-coordinate and analytic Wilson B-matrix source;
- CM5/Mayer observables when available and documented non-QM surrogates;
- continuous coordination, electronegativity and polarizability descriptors;
- posterior structural refinement and publication-grade reports;
- installed `oracle`, `oracle-perception`, `matrix-oracle` and `oracle-gui`
  entry points, without repository-root source launchers.

SMITH owns SONIC construction, LINK owns realization and optimization,
MORPHEUS owns semiexperimental refinement, ARCHITECT constructs ZAFF fields
and the resident `matrix-zaff` backend evaluates them.

## Installation

```bash
python3.11 -m venv /chosen/path/oracle-venv
source /chosen/path/oracle-venv/bin/activate
python -m pip install --find-links /path/to/release/wheels matrix-oracle==0.1.0rc8
oracle doctor
```

The clean-install verifier checks the wheel surface, installed entry point,
bundled examples, topology/ring/aromaticity results, synthon classes and
release checksums outside the source checkout.

## Release gate

The formal tag is created only after the coherent wheelhouse, isolated imports,
dependency graph, complete test suite and clean ORACLE installation all pass
from the same committed revision.
