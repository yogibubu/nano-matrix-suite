# Extended ring reconstruction inputs

This benchmark demonstrates the user-facing input contract on two demanding
classes.  Crown ethers are supplied directly as SMILES; [6]helicene is supplied
as XYZ because an ordinary achiral SMILES does not select its three-dimensional
helical enantiomer.  From either input, the program perceives connectivity,
constructs and canonically orders the ring graph, selects the coupled block,
applies the targets, transports attachments and performs the final graph and
orientation audits automatically.

The crown series comprises 12-crown-4, 15-crown-5, 18-crown-6 and 21-crown-7.
It tests chemically alternating heteromacrocycles from 12 to 21 ring atoms.
For [6]helicene, separate targets are applied to one terminal and one internal
benzene ring in the six-ring fused block.  A signed terminal-plane helicity
scalar is retained to verify that the helical hand does not invert.

The SMILES records and the [6]helicene three-dimensional conformer are from
PubChem CIDs 9269, 36336, 28557, 93160 and 98863 (accessed 2026-07-22).  The
original PubChem SDF is retained beside the derived XYZ input.

Run from the repository root with:

```bash
python benchmarks/smith/extended_ring_reconstruction/run_validation.py
```
