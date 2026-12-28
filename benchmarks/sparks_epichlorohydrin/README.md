# Epichlorohydrin g-II: complete removal sources in a common continuum

## Electronic acquisition

One explicitly authorized Gaussian NR2/aug-cc-pVDZ point at the published
fixed g-II geometry (68% reported conformer population), 8 threads and
128 GB on verified oracle.sns.it. No optimization, Hessian or electronic
rerun. The complete signed vectors for all four poles are recovered from
the same preserved RWF with the general saved-vector exporter, including
the full native MO map and independent AO-metric norm checks.

The 5.5-GB RWF remains on Oracle at
`/local/scratch/home/enzo/sparks_epichlorohydrin_nr2_20261107/job.rwf`.
The compact formatted checkpoint, electronic log, signed-vector exports,
checks and input are saved here. The initial shell environment failure
occurred before Gaussian started; it did not create an electronic rerun.

## Fixed-field source comparison

The general `scripts/compare_sparks_orbital_sources.py` selects four channels
and projects the full Dyson, closest occupied canonical orbital with the
same norm, and unit-norm canonical orbital into one shared continuum.
One factorization per electron energy serves all 36 source columns.
The density, potential, boundary, electron energy and removal energy are
identical across each source comparison. The same-norm comparison isolates
orbital shape; the unit source independently checks norm scaling.

MAC-STUDIO (Mac15,14) runs all continuum work, one numerical thread.
The four-energy lmax=11 comparison takes 177.85 s. A one-energy lmax=13
control at 1.2 hartree takes 217.27 s. Full amplitudes and reports are
in `results-20261107/continuum-pilot` and `continuum-l13-control`.
Input specifications are in `proposal-20261107`.

At electron kinetic energy 32.65 eV the first/third source ratios remain
2.919–2.999 and 0.221–0.242 across the two angular spaces. Absolute Dyson
cross sections change by -12.71%, +3.56%, -7.66% and -3.19%; anisotropy
changes reach 0.119. This is a source-shape demonstration, not a converged
experimental or conformer-averaged spectrum. No further acquisition is
part of this finite campaign.

Reference: Schio et al., J. Chem. Phys. 164, 204301 (2026),
https://doi.org/10.1063/5.0333577; geometry in the public supporting material
https://arxiv.org/html/2602.23223v1#S4.SS4.

Example (on a verified compute host, with dependencies installed):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
python scripts/compare_sparks_orbital_sources.py \
  --specification continuum-pilot.json --output continuum-pilot
```

Replace the checkpoint paths in the supplied JSON with the local paths
of `job.fchk` and `dysons.log`. No third-party electronic executable is
called by this source-comparison command.
