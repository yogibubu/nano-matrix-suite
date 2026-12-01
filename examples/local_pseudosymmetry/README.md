# SMITH local-pseudosymmetry examples

These Cartesian inputs exercise the local-SALC contract on chemically named,
high-coordination structures rather than anonymous center/ligand unit tests.

- `sf6_distorted.xyz`: a slightly distorted octahedral SF6 structure (CN 6).
- `zrf8_square_antiprismatic.xyz`: an idealized square-antiprismatic
  [ZrF8]4- structure (CN 8).

Run either case with:

```bash
matrix oracle import INPUT.xyz OUTPUT.xyzin
matrix smith build OUTPUT.xyzin --local-salc
matrix smith report OUTPUT.xyzin OUTPUT_smith_report.txt
```

For the deliberately distorted SF6 geometry, use
`--local-zeff-tolerance 0.1 --local-distance-tolerance 0.05` to treat the six
fluorine ligands as one pseudosymmetric class. The idealized ZrF8 case uses the
defaults.

The report records ligand classes, local group, selected template, fit score,
margin from the second template, thresholds, frozen assignment and any generic
fallback. The molecular point-group projection remains a separate final step.
