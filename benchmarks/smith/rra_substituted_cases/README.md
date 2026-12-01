# Direct substituted-ring cases from the RRA study

Table IV of Lema-Saavedra and Fernandez-Ramos, *J. Chem. Phys.* **164**,
074109 (2026), DOI `10.1063/5.0315467`, includes
3R,5S-dichloro-1,2-dithiolane, 3S,5S-dichloro-1,2-dithiolane and
3S-chloro-1,2-dithiolane. These are the paper's explicit substituted-ring
examples and therefore provide a more discriminating comparison than an
unsubstituted hydrocarbon alone.

This gate uses one published `(q2, phi2)` pair for each molecule.  The IUPAC
S1--S2--C3--C4--C5 order used in Table IV is exactly the deterministic ORACLE
order for these inputs.  Since the published heights are proportional to
`cos(phi2 + 4*pi*(j-1)/5)`, their MATRIX Cartesian CP representation is
`[q2*cos(phi2), -q2*sin(phi2)]`.  This tests the geometric operation, not a
repetition of the paper's electronic-structure optimization. Acceptance
requires the full CP target, every molecular bond, the complete independently
perceived graph, rigid substituent bodies and the sign of the oriented volume
at every nonplanar four-coordinate center to be preserved.

SMILES geometries are generated reproducibly by MATRIX SWITCH in
`strict-switch` mode and then passed through the canonical GFN-FF relaxation.
They are geometry/topology test inputs, not electronic-structure minima. Each
manifest records software versions and input/output checksums.

Run:

```bash
python benchmarks/smith/rra_substituted_cases/run_validation.py
```

Complete reconstructed geometries, Keymaker manifests and the machine-readable
summary are written below `results/`.
