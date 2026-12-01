# NEO

**Neural Equilibrium Observables** uses the updated geometry refiners supplied
in the `modelli_aggiornati` export. NEO evaluates the frozen, three-seed
equivariant ensembles with NumPy. Its model manifest records hashes for the
NumPy weights and for the source PyTorch checkpoints. The two ensembles
were refit on 340 pairs, which include saccharin.

## LINK correction

NEO is installed with the nano-MATRIX suite. Request the correction explicitly.

```sh
matrix link optimize molecule.xyz --run-dir run-gfn2 \
  --coordinate-kind cartesian --backend matrix-gfn2 --method MATRIX-GFN2 \
  --geometry-correction
```

The NEO wheel contains the three xTB weights used by LINK. Supply an
alternate compatible xTB ensemble with `--geometry-correction-model DIR`,
where `DIR` contains `manifest.json` and its NumPy weight files. The
`--no-geometry-correction` switch remains accepted. Correction applies only
after gas-phase MATRIX-GFN2 minima converge. LINK reports the stationary
geometry and energy, then writes a separate Cartesian geometry fit to the NEO
covalent bond and angle targets. Hydrogen-bond predictions remain in the
report as internal observables.

NEO is built alongside the other suite components when building a local wheelhouse.

## HPCS2

For existing HPCS2 geometries, call
`matrix_neo.predict(symbols, coordinates, source="hpcs2", model_dir=directory)`.
Point `directory` to the NumPy model export from `modelli_aggiornati/web_app/models`.
The supplied Cartesian coordinates are in Å. Predictions carry zero-based
atom indices, covalent and hydrogen-bond targets, and source checkpoint hashes.
The archived parity checks include saccharin for reproduction and water and
fructose for numerical cross-checks.
