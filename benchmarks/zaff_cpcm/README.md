# ZAFF CPCM, deformable cavity, and charge-response benchmarks

This benchmark exercises the scientific and scaling contracts used by the
ZAFF electrostatics and polarization manuscript:

- the centered-sphere CPCM identity;
- continuity across sphere, prolate, oblate, and triaxial affine cavities;
- analytic relaxed gradients and Hessian-vector products;
- deterministic parallel SENTINEL population evaluation;
- direct/FMM Gaussian charge-response matrix-vector products when `fmm3dpy`
  is installed.

Run from the MATRIX checkout:

```bash
python benchmarks/zaff_cpcm/run_benchmarks.py \
  --output benchmarks/zaff_cpcm/results.json
```

The JSON records platform information, inputs, timings, numerical errors, and
whether the optional FMM benchmark was available. Timings are descriptive,
not hard test thresholds; correctness contracts remain in the test suite.

## Uracil microsolvation shells

`prepare_uracil_water_clusters.py` generates deterministic starting structures
with 4, 5, 6, 8, or 10 water molecules.  The committed structures in
`uracil_water/` were optimized independently with GFN-FF on `researcher@oracle.example.invalid`.
A complete Cartesian Hessian was calculated at every optimized structure:
none has an imaginary vibrational frequency, so all seven structures are
verified local minima rather than geometry-only stationary candidates.
The drawing script marks a hydrogen bond when H···O is at most 2.50 Å,
D–H···O is at least 135 degrees, and donor and acceptor belong to different
molecules:

```bash
python benchmarks/zaff_cpcm/draw_uracil_water_clusters.py \
  --structures benchmarks/zaff_cpcm/uracil_water \
  --output benchmarks/zaff_cpcm/uracil_water/uracil_water_clusters.png \
  --summary benchmarks/zaff_cpcm/uracil_water/summary.json
```

The optimized 4/5/6/8/10/12/14-water structures contain
6/6/6/9/13/13/16 hydrogen bonds, respectively.  The 14-water shell covers the
solute most completely and is nearly spherical (principal-axis ratio 1.019).
`summary.json` preserves energies, iterations, Hessian status, lowest
frequencies, principal semiaxes, and hydrogen-bond counts.

## Large TIP3P-FB Monte Carlo

`run_tip3p_fb_mc.py` is the large-system SENTINEL baseline corresponding to
the pure-water calibration in Mancini et al. (JCTC 2022).  Its default
21 x 20 x 19 Å ellipsoid contains 1112 rigid TIP3P-FB waters, compared with
1114.6 waters estimated from the model density for the paper's 20 Å sphere.
Translation, rotation and coupled rigid-body moves have distinct pooled
adaptive scales. The default production kernel mixes eight-trial
configurational-bias moves, exact force/torque-biased MALA moves, and rare
reversible collective transformations of hydrogen-bonded water pairs. Every
move updates the TIP3P-FB pair energy, resident Morse-Gaussian `UvdW`, and
ellipsoidal CPCM modal moments incrementally. All force and torque components,
including CPCM and confinement, are analytic.

The derivative contract has three genuinely separate execution paths:
energy-only for Monte Carlo and screening, analytic energy plus gradient for
force bias, dynamics, and optimization, and analytic energy, gradient, plus
full Hessian for stationary-point characterization and frequencies.  The
energy-only kernels do not allocate or evaluate derivatives, and the
first-order kernels do not allocate or evaluate Hessians.

For large solvent shells, water electrostatics uses a persistent molecular
P2M/M2P tree with analytic multipoles and local updates, while switched
short-range interactions use a persistent cell pair list.  The same backends
serve ordinary, force-biased, and collective moves.  Startup audits compare
both water-pair differences and complete proposal energies with the direct
reference and refuse to run if either the error or measured speedup violates
its contract.  Periodic exact resynchronization bounds accumulated energy
drift, recomputes CPCM moments, and rebuilds all spatial indices.  Checkpoint
and replica-exchange restores likewise rebuild the tree and pair list.
Native-array Monte Carlo proposals and preindexed block adaptation keep the
administrative cost of a local move independent of the total number of
proposal blocks.

Independent replicas can be run concurrently:

```bash
python benchmarks/zaff_cpcm/run_tip3p_fb_mc.py \
  --warmup-sweeps 100 --production-sweeps 300 \
  --output replica-1.npz --seed 61453
```

The revised pure-water control uses the same Ice-Ic/annealing contract as
solute-containing shells while retaining the declared fixed ellipsoid:

```bash
python benchmarks/zaff_cpcm/run_tip3p_fb_mc.py \
  --initialization ice-ic --initialization-seed 815000 --axes 21 20 19 \
  --anneal-temperatures 450 400 350 315 --anneal-sweeps-per-stage 25 \
  --warmup-sweeps 100 --production-sweeps 600 \
  --output pure-water-replica-1.npz --seed 815001
```

The driver writes `replica-1.progress.json` atomically every 25 attempted
rigid-body moves and a complete, atomically replaced `replica-1.partial`
checkpoint every 100 moves by default.  The checkpoint contains the current
geometry and CPCM moments, energy, collected frames, acceptance history,
adaptive proposal state, and the exact random-number-generator state.  A
stopped calculation therefore resumes without changing its Markov chain:

```bash
python benchmarks/zaff_cpcm/run_tip3p_fb_mc.py \
  --warmup-sweeps 100 --production-sweeps 300 \
  --output replica-1.npz --seed 61453 --resume
```

The intervals are controlled by `--report-every-moves` and
`--checkpoint-every-moves`; `--resume-from` accepts an explicit checkpoint.
Partial archives deliberately do not use the `.npz` suffix, so replica
discovery and downstream analysis cannot mistake them for completed results.
On every resume, the CPCM moments and the total energy are rebuilt from the
stored geometry before sampling continues.  Periodic state audits perform the
same direct rebuild during a run.  The requested scaled-moment tolerance is a
resynchronization trigger and diagnostic, not a false-positive stop criterion:
finite roundoff accumulation above it is recorded and replaced by the exact
moments.  Non-finite or grossly inconsistent moments and an excessive direct
energy correction remain fail-closed errors.  Audit frequency and tolerances
are operational controls, so they may be tightened when resuming a checkpoint
without changing the physical Monte Carlo specification.  In the large
uracil--water production, audits occur every five sweeps and therefore precede
every stored ten-sweep frame; stored energies cannot accumulate incremental
numerical drift.

Independent processes can instead form a canonical replica-exchange ladder
by receiving the same ordered `--replica-exchange-temperatures`, a distinct
`--replica-index`, and one shared `--replica-exchange-directory`. Adjacent
swaps use alternating parity and atomic filesystem barriers. Analysis rejects
archives from mixed temperature slots; only archives belonging to the target
temperature may be combined.

`analyze_tip3p_fb_mc.py` combines replica archives and reports O-O, O-H, and
H-H radial distribution functions, first-shell coordination, ellipsoidal
density profiles, hydrogen bonds, tetrahedral order, total dipole, sample
shape, energy convergence, and acceptance.  The pure-water calculation is the
required confinement/density control before adding uracil to the same
large-shell MC protocol.

The same driver accepts a fixed solute.  The solute is centered, typed from
the resident GAFF2 catalogue through continuous ORACLE synthons, and assigned
the complete paired ORACLE electronegativity/Pauling fallback when CM5/Mayer
data are absent.  Solute--water short range uses the ZAFF Exp-PE
modified-Morse form and Gaussian electrostatics; water remains rigid
TIP3P-FB:

```bash
python benchmarks/zaff_cpcm/run_tip3p_fb_mc.py \
  --solute-xyz benchmarks/zaff_cpcm/uracil.xyz \
  --initialization ice-ic --initialization-seed 725000 --padding 18 \
  --anneal-temperatures 450 400 350 315 --anneal-sweeps-per-stage 25 \
  --warmup-sweeps 100 --production-sweeps 600 \
  --output uracil-replica-1.npz --seed 724101
```

The `ice-ic` initializer first puts the solute in deterministic principal-axis
coordinates.  Each ellipsoidal diameter is the corresponding solute van der
Waals extent plus twice `--padding`; nearly equal axes are classified as
spherical, oblate, or prolate without altering their physical extents.  A
proton-disordered cubic-ice
parent lattice is generated at the requested number density.  Directed loop
reversals randomize proton order while preserving exactly two donors and two
acceptors at every periodic oxygen.  A seeded rigid rotation and translation
are applied before clipping the lattice and carving an element-resolved hole
for the solute.  Because clipping and carving remove complete molecules, the
initializer rebuilds the same seeded parent lattice at a compensated density
until the discrete molecule count satisfies the requested density within
`--density-tolerance` (one molecule is the irreducible finite-size
resolution).  Failure to meet the contract after
`--density-compensation-iterations` is explicit rather than silently yielding
an underfilled ellipsoid.  The archive records the target and achieved counts,
parent-lattice and nominal densities, and compensation iterations.  The
independent `--initialization-seed` therefore reproduces
the same starting shell across MC replicas, while `--seed` produces independent
Markov chains.  The decreasing annealing stages precede ordinary equilibration
and production and are included in exact restart checkpoints.

For uracil archives, the analysis first partitions every frame by the exact
site-resolved hydrogen-bond signature at O8, O12, N1--H7, and N3--H9.  Each
topological class is then refined using permutation-invariant nearest-water
distance descriptors. The public implementation lives in `matrix_cypher`;
SENTINEL retains compatibility exports. The benchmark script only handles
files and plots. It writes cluster populations, actual-frame representatives, and
the site-resolved mean hydrogen-bond counts in addition to the bulk-water
observables.

For every reported representative, the analysis additionally writes an
`active.xyz` containing the solute and only the waters directly hydrogen
bonded to it, plus a `freeze-mask.json`.  The latter records zero- and
one-based mobile/frozen atom indices, water identities, and site-resolved
hydrogen-bond membership.  It is the reproducible hand-off for higher-level
optimization and Hessian calculations with the first solvation shell mobile
and the remaining explicit solvent frozen.

## Other molecular solvents

`matrix_architect.solvent_shell` also exposes documented parent lattices for
low-polarity solvents: the orientationally disordered FCC plastic phases of
cyclohexane and carbon tetrachloride, and the experimental Pbca molecular
centers of benzene.  These are only starting packings: seeded Haar
orientations for plastic phases and all benzene orientation guesses must be
annealed with the selected solvent force field before production.  The
provenance DOI is carried by every template.

The generic tool accepts any rigid molecular geometry and a target molecular
number density:

```bash
python benchmarks/zaff_cpcm/prepare_solvent_shell.py --list-templates
python benchmarks/zaff_cpcm/prepare_solvent_shell.py \
  --solute-xyz solute.xyz --solvent-xyz cyclohexane.xyz \
  --template cyclohexane-fcc-plastic --number-density 0.0065 \
  --padding 18 --seed 871 --output solute-cyclohexane.xyz
```

The same deterministic density-compensation solver is used for every molecular
solvent.  For an extended rigid molecule its density contract uses the
conservative ellipsoid accessible to molecular centers; both this fill volume
and the total confinement volume are recorded, so their densities cannot be
confused.  The resulting XYZ and JSON sidecar preserve the ellipsoid,
canonical-frame transform, target and achieved densities, compensation
diagnostics, seed, and molecule count.  The current catalogue
references cyclohexane phase I (DOI 10.1107/S2414314623001141), carbon
tetrachloride phase Ia (DOI 10.1063/1.440896), and solid benzene Pbca
(DOI 10.1038/173075a0).
