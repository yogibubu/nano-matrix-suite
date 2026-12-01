# Complete substituted-ring reconstruction

This benchmark exercises the production path used by Keymaker rather than a
standalone geometry script. ORACLE perceives the complete molecular graph and
labels every atom belonging to any ring. SMITH cuts the selected ring and
transports only connected components having one selected-ring anchor,
reconstructs a modestly changed Cremer-Pople target, and reattaches each
component by a proper rotation between the old and new local ring frames.
Thus a second spiro ring moves as a rigid mono-anchor component, whereas fused
or bridged multi-anchor components remain coupled to the core. ORACLE then
requires the complete bond graph to be unchanged.

The four deterministic SMILES cases cover a single carbon substituent, two
geminal carbon substituents, a substituted oxygen heterocycle, and a spiro
system in which the second ring must be transported without internal
distortion.  Keymaker also audits every nonplanar four-coordinate center, even
when the input format does not carry an explicit stereochemical label.

SMILES geometries are generated reproducibly by MATRIX SWITCH in
`strict-switch` mode and then passed through the canonical GFN-FF relaxation.
They are geometry/topology test inputs, not electronic-structure minima. Each
manifest records software versions and input/output checksums. Run:

```bash
python benchmarks/smith/substituent_repositioning/run_validation.py
```

`results/summary.json` is the machine-readable acceptance record. Each case
also receives the reconstructed XYZ geometry and the complete Keymaker
orchestration manifest.
