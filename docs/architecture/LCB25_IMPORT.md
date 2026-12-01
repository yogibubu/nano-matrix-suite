# LCB25 Import

The LCB25 website provides a database of PCS2, SE and HPCS2 geometries. The
public page exposes three ZIP downloads:

- `PCS2.zip`
- `SE.zip`
- `HPCS2.zip`

ORACLE treats LCB25 as a remote geometry library source. The import flow is:

```text
LCB25 ZIP
  -> local library cache
  -> ORACLE import for each XYZ
  -> enriched XYZ with #SOURCE/#TOPOLOGY/#SYNTHONS
  -> fragment extraction or full-molecule reference search
```

The managed local cache is created with:

```bash
matrix lcb25 fetch
```

By default it writes `data/lcb25/manifest.json`, `data/lcb25/archives/*.zip`
and `data/lcb25/xyz/<dataset>/*.xyz`. The cache directory is intentionally
ignored by git: code and manifests are reproducible, while redistribution of the
downloaded database remains an explicit project decision.

All consumers resolve geometries through this manifest. They must not open the
ZIP files directly or construct paths such as `xyz/PCS2/PCS2`:

```bash
matrix lcb25 list --dataset PCS2
matrix lcb25 resolve water --dataset PCS2
```

The corresponding Python API is
`matrix_link.lcb25_geometry_paths(cache_root, dataset="PCS2")` for a complete
dataset and `matrix_link.resolve_lcb25_geometry(...)` for one molecule. Both
validate the cache schema, reject missing or ambiguous records and filter
archive metadata such as `__MACOSX` AppleDouble files. The manifest therefore
defines one deterministic set of 331 usable PCS2 geometries even though the
upstream archive contains 332 `.xyz`-named members.

LCB25 molecules can be used in two directions:

- as whole-molecule references for MORPHEUS/reference-assisted workflows;
- as fragment libraries through `matrix-fragments` after ORACLE
  topology/synthon preprocessing.

Conversely, an arbitrary query molecule can be fragmented by the same
`#TOPOLOGY/#SYNTHONS` state and compared against LCB25-derived fragments.

Overlap assembly accepts either an explicit external XYZ with `--fragment` or
a manifest-resolved LCB25 name:

```bash
matrix fragments assemble-overlap "$SMILES" output.xyz \
  --lcb25-fragment naphthalene --lcb25-dataset PCS2
```

Both forms enter the same `matrix-fragments` implementation after resolution;
there is no separate LCB25 assembler.

The production retrieval layer combines a Gaussian whole-environment score
with exact/local synthon coverage. For a transferred scalar parameter, donor
weights are the normalized product of similarity and synthon agreement. The
result records the weighted mean, weighted spread, effective donor count and
all source identifiers. No target may donate to its own leave-one-out run.

The tracked phenol experiment in
`benchmarks/zaff/lcb25_leave_one_out/phenol` removes phenol from the candidate
library and reconstructs all 64 fragment targets from the remaining LCB25
entries. All targets find donors; reference-assisted refinement reduces the
geometry residual from 0.01256066 to 0.00594536 in five iterations, with a
maximum Cartesian shift of 0.092666 angstrom. This validates the retrieval
mechanism, not universal force-field transferability. Any FF parameter produced
by the same machinery remains explicitly provisional until tested against the
target Hessian.
