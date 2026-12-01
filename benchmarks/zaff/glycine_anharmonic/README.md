# Glycine anharmonic ZAFF benchmark

This benchmark constructs a molecule-specific ZAFF field for neutral glycine
conformer II from a fresh Gaussian 16 calculation at
`B3LYP/6-31+G(d) EmpiricalDispersion=GD3BJ`.
The reference route includes `Pop=Hirshfeld IOp(6/80=1)`, so ORACLE imports
CM5 charges and Mayer bond orders rather than reconstructing either observable.

The workflow is:

1. tight geometry optimization and analytic Hessian;
2. ORACLE perception and local-SONIC construction;
3. analytic Cartesian gradients at `0, +/-h, +/-2h` along every SONIC;
4. extraction of the internal quadratic matrix, semidiagonal cubics
   `Phi[i,j,j]`, and diagonal quartics;
5. minimal torsional prescans using the reference plus five full-period
   configurations, with the independently acquired `E0`, `G0`, `k2`, `k3`
   and `k4` imposed exactly;
6. controlled promotion to the target level without introducing a dense
   fixed torsional grid;
7. compilation of the readable ZAFF/MM functional form;
8. GF harmonic frequencies from the QM and compiled-MM Hessians.

The final human-readable field is `results/force_field_form.txt`; the Wilson-GF
comparison is `results/gf_frequencies.csv`, while the complete harmonic and
semidiagonal-cubic tensors are stored in the two companion CSV files.
The torsional decisions and the six-point energy tables are stored in
`results/torsion_scans`.  A 24-point default is explicitly forbidden by the
protocol: additional configurations are acquired only after a failed control.

The reproducible Gaussian/ZAFF normal-mode comparison is retained in
`results/normal_qff_comparison`.  It contains the reduced cubic and
semi-diagonal quartic constants, both ZAFF variants (with and without the
`K_iijj` block), and the serialized point-selection and fit audit.
The files `xh_bend_iijj_support.json` and `xh_bend_iijj_support.csv` add the
chemical support audit: 12 X--H stretch/H--X--Y bend pairs pass both the PED
character and shared-X--H-bond tests, and 10 of those have an independently
calculated Gaussian `|K_iijj|` above 100 cm-1.  Selection uses only ZAFF/PED
information; the Gaussian values are validation data.  Torsional pairs are
kept outside this candidate family and remain assigned to scans.

The more restrictive local test is retained in `qm/two_mode_quartic` and
`results/two_mode_quartic.json`.  It assumes that the only initially relevant
stretch--bend quartics couple the locally totally symmetric CH2 or NH2 stretch
to the matching H--X--H bend.  Each pair is determined from four simultaneous
`(+/-s,+/-b)` gradient calculations; consequently the complete glycine test
uses eight GDV gradients and **no displaced Hessian**.  Cubic contamination and
odd cross quartics are separated algebraically from `K_ssbb`.  Promotion uses
only a five-to-one gradient signal/residual test, never the Gaussian reference:
NH2 passes with a ratio of 22.75, whereas CH2 (1.05) remains a diagnostic.

`results/normal_qff_two_mode` projects the promoted NH2 term onto normal modes.
For its dominant bend/symmetric-stretch pair (modes 18 and 23), the absolute
error in the Gaussian `K_iijj` decreases from 269.58 to 200.20 cm-1.  Across
all 852 semi-diagonal quartics the RMS changes only from 637.90 to
637.83 cm-1, as expected for a one-term correction; this comparison is a
validation result and is not used to select the term.

Gaussian reader round-trip inputs live in `inputs`, while the portable external-data
templates live in `qm/gaussian_anharm/readanharm_template`.  Dated remote job
directories, native logs and formatted checkpoints remain local runtime
artifacts and are intentionally excluded from git.

Remote calculations are submitted to `researcher@oracle.example.invalid` with MATRIX's
`matrix-submit` wrapper.  Generated inputs, manifests, logs and numerical
results live below this directory and retain their method and unit metadata.
