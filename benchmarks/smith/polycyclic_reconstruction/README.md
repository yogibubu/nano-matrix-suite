# Coupled polycyclic reconstruction

This gate exercises the production Keymaker workflow on fused azulene, fused
decalin and bridged norbornane. A deterministic nonzero displacement with norm
0.04 A is added to the complete Cartesian Cremer-Pople vector of the first
ORACLE ring. The coupled SMITH solver varies the entire connected ring system,
constrains every internal ring-system bond to its reference value and minimizes
the global change of ring-system valence angles. Exocyclic mono-anchor
components are transported afterward, and a second ORACLE pass must recover
the complete original molecular graph.

Run:

```bash
python benchmarks/smith/polycyclic_reconstruction/run_validation.py
```

The machine-readable summary, complete reconstructed geometries and Keymaker
audit manifests are written below `results/`.
