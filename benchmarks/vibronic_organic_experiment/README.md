# Organic solution absorption and fluorescence

The campaign uses the existing anthracene and p-terphenyl minimum force fields,
all 66/90 vibrational coordinates and standalone SATI on verified Oracle.
`compute.py` evaluates independent 0.25/0.125 fs thermal TD profiles at 300 K,
with Gaussian sigma 100 cm^-1, preserving every completed process on resume.

`fetch_experiment.py` archives the primary PhotochemCAD tabulated experimental
arrays and source-page hashes. `analyze.py` applies photon-frequency factors
and the emission wavelength Jacobian, preserves raw profiles and reports one
explicit absorption-derived translation per molecule, shared with emission.

The user approved two new anthracene optical-property calculations on
1 November 2026. Their exact input hashes, route, 32 threads and 128 GB each
are recorded in `approved-optical-inputs.json`. `run_optical_jobs.py` reuses
the general Gaussian launch-plan, authorization and checkpoint adapters.
`finish_optical_jobs.py` continues after successful checkpoints: it computes
complete FC/HT anthracene profiles in a separate directory, preserves the
original FC calculations, and regenerates the four experimental comparisons.

Run on Oracle, with the qualified standalone environment and executable:

```
python fetch_experiment.py RESULTS
python compute.py INPUTS RESULTS/calculations --executable /path/to/sati-harmonic
python run_optical_jobs.py RESULTS
python finish_optical_jobs.py
python analyze.py RESULTS
```

The continuation script resides in RESULTS alongside the drivers. Electronic
inputs, logs, checkpoints and execution records remain in separate S0/S1
subdirectories. No optimization, finite-difference electronic scan or extra
route keyword is added by the launcher.

Primary reference: M. Taniguchi and J. S. Lindsey, Photochem. Photobiol. 94,
290–327 (2018), doi:10.1111/php.12860. The compound pages record both spectra
in cyclohexane (anthracene C02 and p-terphenyl B02).

## Review controls, 1 November 2026

`review_controls.py ROOT OUTPUT --executable ABSOLUTE_EXECUTABLE` compares the
same 100000-transition FC selector in ESALC-I, full-pool valence DIC, state-specific
Eckart Cartesian coordinates, and a separately labelled fixed-tangent Cartesian
diagnostic. It records primitive-family mixing and atom support separately from
intensity recovery. It reuses completed results. Run only on Oracle.

`metric_sensitivity.py ROOT OUTPUT_JSON` reports all 18 analysis conventions per
anthracene spectrum, without identifying their range as a confidence interval.
`water_renormalized.py --help` describes the fixed-axis Gaussian-width baseline;
it rescales dimensionless displacements and physical-operator derivatives when
replacing oscillator frequencies with GDV fundamentals. It is not an l718 run.

`torsion-proposal/` contains the exact 24 explicitly approved electronic inputs,
the frozen finite acquisition budget, and the approval bound to its SHA256.
`run_torsion_jobs.py PROPOSAL OUTPUT` checks hashes and host identity, uses two
jobs at most (each 32 threads and 128 GB), preserves completed jobs and refuses
to resubmit an unfinished execution without inspection. No extra QM grid points
are acquired. `fit_torsions.py --help` qualifies periodic fits using Architect's
existing Fourier representation; equilibrium E/G/H are constrained, and four
reserved points per state assess energies and gradients. An unqualified fit
cannot be used to generate a claimed converged spectrum. Dense DVR refinement
must evaluate a qualified analytic function and launch zero electronic jobs.
