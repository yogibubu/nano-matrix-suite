# Mass weighted intrinsic reaction coordinates in LINK

Run the public driver with a converged, unconstrained saddle in a normal
LINK electronic input. Energies are in hartree, gradients in hartree/bohr,
and the path length is in sqrt(amu) bohr. Both branches follow the negative
mass-weighted Cartesian gradient. This is path integration, not two geometry
optimizations after displacing the transition state.

```sh
python -m matrix_link.irc saddle.inp --method eulerpc --mode mode.txt --out IRC
python -m matrix_link.irc saddle.inp --method hpc --hessian saddle-hessian.json --out IRC-HPC
python -m matrix_link.irc saddle.inp --method dvv --mode mode.txt --out IRC-DVV
```

`mode.txt` has one row of three Cartesian transition-vector components per
atom, in the same order as the input. Its normalization is immaterial.
`saddle-hessian.json` contains `cartesian_hessian`, in Eh/bohr². If a Hessian
is supplied, the driver checks for exactly one negative mass-weighted mode.
Without one, the mode and the saddle's independent characterization are
inputs; the driver still verifies stationarity and downhill displacement on
both sides. DVV rejects a Hessian input and never constructs or updates one.

The energy/gradient callback uses the normal LINK backend interface. The
same potential and electronic state must be used throughout the path; backend
availability of gradients, not a particular program name, determines support.
Composite or embedded surfaces must be supplied through their consistent
electronic evaluator, with its identity bound into the restart contract.

## Algorithm choice

The default Euler predictor-corrector is a practical gradient-based option.
Its corrector uses a fourth-power distance-weighted interpolant with a shared
directional cubic term, following the improvement of Hratchian and Kraka
(2013). Model Hessians are updated from secants; no electronic Hessians are
requested by this driver. Thus gradient-only does not mean that no approximate
matrix exists internally. HPC uses the same enhanced corrector with a local
quadratic predictor and requires a separately supplied saddle Hessian.

DVV provides the strictly matrix-free alternative. A velocity-Verlet trial
is damped by rescaling its velocity to a prescribed constant norm, as in the original Hratchian--Schlegel algorithm. The direction is retained; force projection is not used as the damping rule.
The full step is compared with two half steps to control its integration
error; uphill and excessively long trials are rejected. Only energies and
gradients enter, even if the receiving program can provide Hessians. As in
other finite-step damped-trajectory IRC algorithms, accuracy must be checked
by reducing the path step. EulerPC/HPC control the local interpolant integration
and the predictor-corrector change; neither this nor endpoint agreement alone
certifies a globally exact path.

The selection is consistent with Gaussian's documented distinction between
HPC, `GradientOnly`/EulerPC, and DVV. There is no universally best choice for
all potentials: reliable curvature favors HPC, expensive second derivatives
favor EulerPC, and avoiding Hessian storage/updates favors DVV. Plain Euler
propagation is not used as a production algorithm.

## Restart and outputs

`contract.json` binds the potential identifier, masses, starting structure,
mode, optional Hessian and all integration settings. Increasing `--max-steps`
continues an unfinished segment. Changing the electronic model, mode or step
policy requires a new run directory. `electronic_cache.json` retains every
evaluated trial so that completed evaluations are not repeated after restart.
Branch checkpoints are written atomically after each accepted step. Fully
completed branches are reused without new electronic calculations.

`forward.json` and `reverse.json` contain accepted coordinates, signed path
lengths, energies, gradient norms and integration diagnostics. Their XYZ
trajectories can be inspected independently. `summary.json` distinguishes
gradient convergence, a step bound and step failure. An unfinished branch is
never labeled a verified connection to a minimum. This driver does not
replace a final physical Hessian when a full minimum classification is needed.

## Sources

- Hratchian and Schlegel, J. Chem. Phys. 120 (2004), 9918–9924,
  [doi:10.1063/1.1724823](https://doi.org/10.1063/1.1724823).
- Hratchian and Schlegel, JCTC 1 (2005), 61–69,
  [doi:10.1021/ct0499783](https://doi.org/10.1021/ct0499783).
- Hratchian and Kraka, JCTC 9 (2013), 1481–1488,
  [doi:10.1021/ct301021y](https://doi.org/10.1021/ct301021y).
- Hratchian and Schlegel, JPCA 106 (2002), 165–169,
  [doi:10.1021/jp012125b](https://doi.org/10.1021/jp012125b).
- Gaussian, [IRC keyword reference](https://gaussian.com/irc/), in particular
  the GradientOnly, EulerPC and DVV options. Gaussian 09 release notes record
  the change of GradientOnly's default from DVV to EulerPC.
- The 2024 study [doi:10.1038/s41467-024-52481-5](https://doi.org/10.1038/s41467-024-52481-5)
  and the 2026 study [doi:10.1021/acs.jctc.5c02073](https://doi.org/10.1021/acs.jctc.5c02073)
  motivate retaining explicit physical path following and distinguishing it
  from mode-based or QRC endpoint validation; they do not prove a universal
  ranking of IRC integrators.
