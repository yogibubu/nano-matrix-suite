# MATRIX-GEOMLEARN

The GEOMLEARN models and training workflow are historical. LINK now uses
the [NEO ensemble](../matrix-neo/README.md) when correction is requested.

Historical replays can call the `version_xtb` predictor directly on a
saved MATRIX-GFN2 geometry.

```python
import numpy as np
from matrix_geomlearn import predict_version_xtb

prediction = predict_version_xtb(
    ["O", "H", "H"],
    np.array([[0., 0., 0.], [0.758602, 0., 0.504284],
              [-0.758602, 0., 0.504284]]),
)
```

The returned bond targets contain the three-seed valence prediction followed
by the signed analytic core--valence restoration. Cartesian realization is
provided by `realize_internal_coordinates` in `matrix_geomlearn.postprocess`.

The frozen L0 model from `version_1` is exposed through the same interface:

```python
from matrix_geomlearn import predict_l0

prediction = predict_l0(symbols, coordinates)
```

`predict_l0` is the B3LYP/6-31+G*-D3BJ geometry-correction model. It uses its
own frozen three-seed weights and manifest, while sharing the descriptor,
core--valence restoration, diagnostics, and Cartesian realization contract
with `predict_version_xtb`. A caller can therefore select `l0` or
`version_xtb` without changing downstream tools.

`matrix-geomlearn` learns residual corrections from LCB26 MATRIX-GFN2 optimized
geometries to PCS2 and selected BDPCS3 reference geometries. The current
model predicts bond-length, valence-angle, and torsion corrections. A
post-optimization path
realizes those predictions as Cartesian coordinates.

## Method

The tool builds molecular graphs and atomic descriptors with the existing
ORACLE topology pipeline from each XTB source geometry. Descriptors include
element, coordination, electron domains, local covalency, delocalization,
strain, sigma/pi indices, and the existing geometric charge and Pauling bond
order estimates. Source geometry, local bond-order information, and atomic
features feed an equivariant scalar/vector message-passing network. Directed graph edges retain
separate labels for covalent bonds, short spatial contacts, and geometrically
identified intramolecular hydrogen bonds. Bond and angle heads share the same
molecular representation and produce bounded residual corrections. The v3
model adds learned global molecular context at every block and dropout in
scalar updates and primitive heads. The v4 model also exposes invariant
contractions of equivariant vector channels to bond and angle heads. It retains
native MATRIX-GFN2 geometries and ORACLE descriptors.
The v5 bond-focused model additionally exposes normalized endpoint synthon
descriptors directly to the bond head as exchange-symmetric sums and absolute
differences; this is a readout change, not a change in source descriptors.

Models are selected on a deterministic heavy-atom graph-label split, with
two width/depth choices and three random seeds. AdamW uses a validation-driven
learning-rate scheduler and early stopping. The test partition is evaluated
only after model selection. The train report records the full partition,
candidate scores, per-molecule test errors, final model hash, and hydrogen-bond
candidate count. The default split seed is `20261011`.

## Run

From the nano-MATRIX checkout, after installing this package and its declared
dependencies:

```sh
matrix-geomlearn prepare \
  --repo /path/to/nano-MATRIX \
  --output /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_synthon_v1/dataset.pt

matrix-geomlearn train \
  --dataset /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_synthon_v1/dataset.pt \
  --output /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_readout_v5 \
  --focus-bonds

matrix-geomlearn blend \
  --dataset /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_synthon_v1/dataset.pt \
  --model-a /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_synthon_v1/model.pt \
  --report-a /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_synthon_v1/report.json \
  --model-b /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_readout_v5/model.pt \
  --report-b /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_readout_v5/report.json \
  --output /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_readout_v5/ensemble.json

matrix-geomlearn predict \
  --model /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_readout_v5/ensemble.json \
  --xyz molecule.xyz --charge 0 --multiplicity 1 --output prediction.json

# Optional: bond-only CatBoost expert on the same source descriptors.
matrix-geomlearn train-bond-booster \
  --dataset /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_synthon_v1/dataset.pt \
  --base-ensemble /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_readout_v5/ensemble.json \
  --split-report /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_readout_v5/report.json \
  --output /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_booster_v1

matrix-geomlearn predict \
  --model /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_booster_v1/booster.json \
  --xyz molecule.xyz --output boosted_prediction.json

# Staged bond model: fit C-C/C-H first, then add all other bond types.
matrix-geomlearn train-bond-core \
  --dataset /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_synthon_v1/dataset.pt \
  --base-ensemble /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_readout_v5/ensemble.json \
  --split-report /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_readout_v5/report.json \
  --output /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_core_v1

matrix-geomlearn train-bond-extension \
  --dataset /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_synthon_v1/dataset.pt \
  --core /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_core_v1/core.json \
  --split-report /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_readout_v5/report.json \
  --output /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_extension_v1

matrix-geomlearn predict \
  --model /path/to/nano-MATRIX/data/lcb26/models/xtb_pcs2_bond_extension_v1/extension.json \
  --xyz molecule.xyz --output staged_prediction.json
```

For direct use from an uninstalled checkout, set `PYTHONPATH` to this package's
`src` directory and run `python -m matrix_geomlearn.cli` with the same arguments.

## Post-optimization MATRIX-GFN2 correction

The historical Cartesian correction can still be reproduced with
`matrix_geomlearn.postprocess.correct_optimized_geometry` and an explicit
checkpoint.

The historical postprocessor writes `geometry_xtb_stationary.xyz`,
`geometry_corrected.xyz`, and `geometry_correction.json` under the run
directory. The corrected Cartesian geometry jointly fits the predicted bond
lengths, valence angles, and (for the higher-order model) torsions using a
least-change restraint to the XTB conformer.
The JSON records realized-target deviations and equilibrium rotational
constants A, B, C in MHz, calculated with nano-MATRIX's standard isotope
masses. They are **not** vibrationally corrected constants. The XTB energy,
gradient, Hessian, and stationary-point status belong only to the uncorrected
optimized geometry; the corrected geometry is a learned post-processing
prediction and must not be treated as an XTB stationary point. No correction
is produced for unconverged runs or non-MATRIX-GFN2/TS optimizations.

## Current LCB26 model

The current bond-focused checkpoint and report are stored in
`data/lcb26/models/xtb_pcs2_bond_readout_v5/`. It uses width 96, four
message-passing blocks, and seed 19, selected by mean validation bond MAE
across seeds 7, 19, and 31. On the same 34-molecule test partition, bond MAE
is 0.00287 A and angle MAE is 0.4752 degrees. The full partition and
per-molecule errors are in `report.json`. Older checkpoints remain loadable.

The two checkpoints can be blended with separate bond/angle weights fitted
exclusively on the validation partition. The saved `ensemble.json` uses model
paths relative to the manifest and verifies checkpoint hashes at load time.
On the same test, the v2+v5 blend has bond MAE 0.002843 A and angle MAE
0.4732 degrees. It removes 53.18% of the source bond MAE.
Neither the blend weights nor architecture were selected using test labels.
Because this test partition has been inspected during iterative development,
these values are development results, not an independent prospective estimate;
external validation is still required.

An optional bond-only CatBoost expert uses exactly the existing source-side
ORACLE endpoint descriptors, source length, and geometric bond order. Four
depth/loss candidates and their blending weights are selected on validation;
the angle prediction remains that of the base equivariant ensemble. The
selected depth-6 MAE expert has 21.5% weight. Its stored
`xtb_pcs2_bond_booster_v1/booster.json` verifies both the native CatBoost model
and the base ensemble by SHA-256 before inference. On the same development
test, this composite gives bond MAE 0.002728 A and angle MAE 0.4732 degrees.
Install the optional `tree` dependency to train or use it. This number is
not an independent prospective estimate because the test partition has been
consulted during development.

The exploratory `train-bonds` fine-tuning experiment is retained in
`xtb_pcs2_bond_specialist_v1/`. Although it improved validation bond MAE,
its single checkpoint did not outperform the selected v2+v5 blend on test.

The current descriptor charges and bond orders are geometric ORACLE estimates;
they are not GFN2 SCC/CM5 charges or Mayer bond orders. The prediction is an
internal-coordinate proposal and should be checked before using it to generate
Cartesian structures, rotational constants, or spectra.

## PCS2 + BDPCS3 extension

`data/lcb26/geometries/BDPCS3/manifest.json` selects 156 BDPCS3 references whose
element-labelled molecular graphs are absent from PCS2. The correction from
DPCS3 is made by the existing SMITH `coordinate_kernel.modify_geom` tool; geometry
learning does not implement a second BDPCS3 correction. Run
`tools/validation/run_lcb26_keymaker_gfn2_geometries.py --source-level BDPCS3`
to optimize these structures with the resident KeyMaker/MATRIX-GFN2 calculator
(NN disabled). The completed archive has 156/156 converged geometries, five
of which required a restart from the last Cartesian geometry. The DPCS3
archive lacks explicit electronic-state metadata, so this batch assumes
neutral species, singlet for even electron counts and doublet for odd counts.

`matrix-geomlearn prepare --include-bdpcs3` combines the optimized geometries
with PCS2 targets and the selected BDPCS3 targets. After near-duplicate audits,
the model in `data/lcb26/models/xtb_pcs2_bdpcs3_synthon_v1/` was trained on
318 PCS2 and 152 BDPCS3 unique pairs. Two near-identical XTB geometries with
conflicting BDPCS3 labels were excluded from fitting. The held-out test has
37 pairs and gives bond MAE 0.00525 -> 0.00249 Angstrom and angle MAE
0.583 -> 0.366 degrees. The seven BDPCS3 test pairs give bond MAE
0.00380 -> 0.00145 Angstrom; their small number limits generalization claims.
The previous PCS2-only v5 checkpoint gives 0.00246 Angstrom on those same
seven pairs. The model remains available for historical replay. The stationary geometry and
its energy are recorded separately from the learned geometry.

For a source geometry with an exactly linear valence angle, the Cartesian
realizer retains 180 degrees instead of using an out-of-range or slightly bent
network prediction. A differentiable vector-sum constraint handles this limit;
the remaining bond and angle targets are unchanged. Linear rotors report
`A: null` because the axial rotational constant is undefined. The complete
post-optimization path succeeds on all 37 held-out test geometries, including
carbon dioxide and propadienthione.

`matrix_geomlearn.learning` provides a task-independent supervised training
engine. A future task can supply its own model, batch iterator, differentiable
loss, and validation score while reusing reproducibility, optimization,
scheduling, checkpoint selection, and gradient safety checks. An optional MACE
dependency is declared, but no MACE backbone is included in this checkpoint.

## Explicit 1-2/1-3/1-4 geometry model

The higher-order model in
`data/lcb26/models/xtb_pcs2_bdpcs3_higher_order_v1/model.pt` adds explicit
topological-distance labels for 1-2, 1-3, and 1-4 message-passing edges. A
periodic torsion head predicts 1-4 phase corrections in addition to bond
lengths and valence angles. The historical postprocessor realizes all three
families jointly in Cartesian coordinates using ORACLE's dihedral definition. The earlier v5
checkpoint remains loadable through the historical Python postprocessor. The
workflow retains the original xTB stationary geometry and its energy.

Three scaffold-disjoint BDPCS3 cross-validation folds evaluated all 152
BDPCS3 pairs out of fold. Relative to the previous network, bond MAE is
0.00268 versus 0.00273 A (no resolved difference), angle MAE is 0.429 versus
0.412 degrees, and heavy-atom Cartesian RMSD after rigid alignment is
0.04185 versus 0.03360 A. The paired scaffold-bootstrap 95% interval for the
RMSD difference (new minus old) is -0.01425 to -0.00352 A. The 93 records
with candidate intramolecular hydrogen bonds improve from 0.04294 to
0.03715 A in heavy-atom RMSD. These are BDPCS3-reference results, not
experimental rotational-constant comparisons. Full per-molecule outputs and
fold checkpoints are in `benchmarks/geomlearn_bdpcs3_cv/`.

The final default checkpoint was trained with the fixed CV-qualified
architecture on 418 pairs, with 52 scaffold-disjoint pairs reserved for
early stopping; its exact split and hash are in the adjacent `report.json`.
To reproduce this checkpoint from the existing paired dataset:

```sh
matrix-geomlearn train-higher-order \
  --dataset data/lcb26/models/xtb_pcs2_bdpcs3_synthon_v1/dataset.pt \
  --repo . --output data/lcb26/models/xtb_pcs2_bdpcs3_higher_order_v1
```

## Staged C-C/C-H bond model

`xtb_pcs2_bond_core_v1/core.json` routes C-C and C-H bonds to two separately
trained CatBoost experts; all other bonds retain the base equivariant
prediction. `xtb_pcs2_bond_extension_v1/extension.json` adds one expert for
other bond types. The extension refers to the immutable core by hash and is
required to leave all C-C/C-H predictions exactly unchanged. This was checked
bitwise on all 318 molecules. Both stages use only source-side descriptors and
the unchanged scaffold partition; architecture and blending weights were
selected on validation.

On the development test, C-C has 145 bonds from 26 molecules (21 scaffolds):
source MAE 0.007414 A, corrected MAE 0.003494 A. C-H has 188 bonds from 32
molecules (25 scaffolds): source MAE 0.002887 A, corrected MAE 0.001212 A.
The scaffold-cluster bootstrap 95% intervals for corrected MAE are
0.002174-0.005112 A for C-C and 0.000902-0.001623 A for C-H. These intervals
account for within-scaffold dependence; they do not make the repeatedly
inspected development test independent. The extension's other-bond expert has
only a small effect (validation MAE 0.003796 to 0.003787 A for 50 bonds), and
does not change the frozen C-C/C-H results. The stage-specific reports list
per-molecule errors and all selected candidate scores.
