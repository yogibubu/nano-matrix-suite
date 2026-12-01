# Substituted polycyclic reconstruction

This benchmark composes the two production operations exercised separately by
the complete-substituent and coupled-polycycle gates.  Keymaker changes one
Cremer--Pople target inside a connected fused or bridged ring block while a
heavy mono-anchor substituent is detached, transported as a rigid body in its
proper local frame and reattached.

The two deliberately stereochemical inputs are methyl-decalin (fused) and
chloro-norbornane (bridged).  Acceptance requires coupled convergence, exactly
one heavy substituent component, preservation of every molecular bond and the
independently perceived ORACLE graph, negligible substituent-rigidity error,
and retention of the signed tetrahedral volume at every nonplanar
four-coordinate center.  Thus this is a compositional test of the complete
Keymaker workflow rather than two adjacent feature demonstrations.

SMILES geometries are generated reproducibly by MATRIX SWITCH in
`strict-switch` mode and then passed through the canonical GFN-FF relaxation.
They are geometry/topology test inputs, not electronic-structure minima. Each
manifest records software versions and input/output checksums.

Run from the repository root with:

```bash
python benchmarks/smith/substituted_polycyclic_reconstruction/run_validation.py
```

Inputs, reconstructed XYZ geometries, complete workflow manifests and the
machine-readable aggregate are stored under `data/` and `results/`.
