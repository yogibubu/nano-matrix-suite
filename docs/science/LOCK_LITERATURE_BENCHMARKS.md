# LOCK open-shell rovibrational literature benchmarks

## Selection

The qualification set separates three numerical questions that should not be
hidden in one aggregate residual.

1. **OH, X 2Pi:** the four 18-cm lambda-doublet/hyperfine frequencies form a
   closed transition network. They test assigned-frequency fitting, gauge
   removal, data rank, and combination differences against the JPL catalog.
2. **CCN, X 2Pi:** the bending fundamental is a measured Renner--Teller system.
   Its accurately reported band origin tests the rovibronic fit path, while the
   reported epsilon times omega scale is used for an exact two-state operator
   limit.
3. **CH3CO, X 2Sigma:** this is the first experimental report of electron
   spin--torsion coupling in a methyl internal rotor. Its reduced Hamiltonian
   directly tests the periodic DVR momentum operator and the symmetry-dependent
   fine splitting that LOCK needs for LAM plus spin calculations.
4. **CH3O, X 2E:** the complete public Supporting Information supplies 970
   assigned transitions, the SPFIT parameter and residual files, and the
   3148-line catalog.  It tests a degenerate-electronic-state radical with
   Jahn--Teller, spin--orbit, spin--rotation, and three-proton hyperfine terms.
5. **HO2, X 2A'':** a deterministic six-line holdout tests whether a LOCK fit
   predicts assigned radical lines that were excluded from optimization.
6. **2-methylfuran:** the complete BELGI supplementary line list tests the
   rho-axis $K$ contraction and a 21-parameter refinement on 17,894 lines
   through $J=70$.

## Primary sources

- B. J. Drouin, “Isotopic Spectra of the Hydroxyl Radical,” *J. Phys. Chem. A*
  **117**, 10076–10091 (2013), DOI
  [10.1021/jp400923z](https://doi.org/10.1021/jp400923z). The exact frozen
  catalog records come from the official
  [JPL OH entry](https://spec.jpl.nasa.gov/ftp/pub/catalog/c017001.cat).
- M. D. Allen, K. M. Evenson, D. A. Gillett, and J. M. Brown, “Far-Infrared
  Laser Magnetic Resonance Spectroscopic Study of the nu2 Bending Fundamental
  of the CCN Radical in Its X 2Pi State,” *J. Mol. Spectrosc.* **201**, 18–29
  (2000), DOI [10.1006/jmsp.2000.8075](https://doi.org/10.1006/jmsp.2000.8075).
- L. H. Coudert *et al.*, “Evidence for Electron Spin-Torsion Coupling in the
  Rotational Spectrum of the CH3CO Radical,” *Phys. Rev. Lett.* **134**, 173001
  (2025), DOI
  [10.1103/PhysRevLett.134.173001](https://doi.org/10.1103/PhysRevLett.134.173001).
- M.-A. Martin-Drumel *et al.*, “Submillimeter-Wave Spectroscopy of the CH3O
  Radical,” *J. Phys. Chem. A* **129**, 754–761 (2025), DOI
  [10.1021/acs.jpca.4c07638](https://doi.org/10.1021/acs.jpca.4c07638), with
  public Supporting Information DOI
  [10.1021/acs.jpca.4c07638.s001](https://doi.org/10.1021/acs.jpca.4c07638.s001).

## Acceptance and scope

The OH least-squares problem must have rank three after fixing one term-value
origin, close the four-line cycle, and reproduce all lines within 0.5 Hz. The
CCN 2 by 2 eigenvalues must agree with the analytic result within 10 nanohertz
in frequency units. The CH3CO DVR and explicit Fourier matrices must agree
within 0.2 Hz for the first eight levels in each tested block, and the k=0
ground-state spin--torsion splitting must vanish to the same tolerance.

The CH3CO paper reports 275 millimeter/submillimeter and 96 hyperfine-resolved
transitions, but its public article source does not contain the assigned line
table. No author request is part of this work. The numerical replacement uses
the public CH3O set: fitting the records at or below 371 GHz with official
SPFIT and predicting the 411 higher-frequency records gives a blind RMS of
2.385872 MHz. The 559-record training RMS is 0.047703 MHz; the distributed
all-data fit has an RMS of 0.097572 MHz.

The same report contains an independent LOCK holdout on the 34-line public
Saito HO2 subset. Fifteen rotational, distortion, spin-rotation, and hyperfine
parameters are fitted to 28 lines; the six frequency-stratified blind lines
have an RMS of 0.210567 MHz. This is the current numerical LOCK comparison.
The CH3O aggregate `N,K,v,nn,F` quantum numbers have a versioned importer and
all 38 effective operator matrices are now constructed by the general native
CALPGM tensor engine. The recorded transition fit still uses the external SPFIT
compatibility backend; a native spectral-parity claim awaits connection of
these matrices to the CALPGM block and line-assignment layer.

The full 2-methylfuran RAM calculation has rank 21/21, an observed-frequency
RMS of 0.108852 MHz, no residual above 1 MHz, and a 0.003455 MHz RMS difference
from the published BELGI calculated frequencies. An independent replay from
the frozen parameter and assignment artifact reproduces all 17,894 LOCK
frequencies within $1.04\times10^{-7}$ MHz. The contracted-basis derivatives
include the response of retained torsional eigenvectors to $V_3$, $V_6$,
$\rho$, and the fourth-order torsional coefficient.

The final unregularized continuation reaches a 0.000468 MHz LOCK--BELGI RMS at
rank 21/21.  Local primitive-vector overlap tracking gives mean squared overlap
0.9810 in the selected $J=68$--70 clusters and lowers that high-J subset differential from
0.545250 to 0.478084 MHz.  The larger local value is expected because overlap
tracking follows individual states only; the final sub-kHz equivalence also
uses the connected transition network to resolve coordinated ladder exchanges.

For the 124-parameter CH$_3$SH RAM36 case, the full fixed-parameter replay
covers 27,279 components through $J=61$ at MW/FIR RMS values of
0.129001/0.125531 MHz.  Adaptive per-J retention reduces the recorded runtime
from 70.11 to 59.25 s.  A $J=37$--39 overlap audit gives mean squared overlap
0.9763 in the selected clusters and changes the local RMS by only 0.000046 MHz, confirming that another
nonlinear fit or a different state assignment is not warranted by the public
frequency precision.

A separate structural qualification uses two coupled threefold motions with a
product DVR. It recovers all nine $C_3\otimes C_3$ sectors and contracts
anisotropic electron spin rotation, zero-field splitting, quadrupole,
electron–nuclear, nuclear spin–spin, and intensity operators in the same LAM
basis. The result contains 48 retained hyperfine levels and 688 lines, with a
maximum Hermiticity defect of $2.73\times10^{-11}$ MHz.

Reproduce the report with:

```bash
python tools/validation/validate_lock_radical_blind.py --check
python tools/validation/validate_lock_ram_k.py \
  --full --output lock-ram-k-full.json --check
python examples/lock/multi_lam_spin/run.py \
  --out lock-multi-lam-spin.json
python tools/validation/validate_lock_scientific_suite3.py \
  --output lock-scientific-suite3.json --check
```

Passing `--spfit /path/to/spfit` replays the frozen SPFIT split as well as the
LOCK fit. The report is stored in
`docs/reports/lock_radical_blind_benchmark_20261015.json`.
