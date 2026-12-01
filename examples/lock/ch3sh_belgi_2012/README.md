# CH3SH independent RAM qualification

This fixture starts the independent qualification of LOCK on methanethiol. It
is separate from the 2-methylfuran development case and uses the two public
observed/calculated BELGI line files in CDMS catalog 1084.

The source files cover A and E symmetry and `vt=0,1,2`. They contain 1,944
observed frequencies through `J=40`, together with published calculated
frequencies. `source_manifest.json` records the URLs and SHA-256 digests.

Normalize and audit the files with:

```bash
python examples/lock/ch3sh_belgi_2012/import_cdms.py --check
```

This creates `lines.csv.gz` and `import_report.json`. The official complete
2012 supplementary output is also retained as `source/JCP_2012_suppl.txt`; it
contains the 78-parameter, 20,091-datum BELGI fit with standard deviation
1.073514. The subsequent 2019 RAM36 qualification is implemented in
`../ch3sh_ram36_2019`: 6,965 microwave and 16,345 far-infrared frequencies,
`vt=0,1,2`, `J<=61`, `Ka<=18`, and 124 fitted parameters.

Acceptance gates for the LOCK benchmark are:

1. reproduce the 2012 published calculated columns at their printed precision;
2. fit a deterministic training split and predict a connected blind holdout;
3. retain full numerical rank after parameter screening;
4. reproduce the result from a serialized checkpoint;
5. cross-check the complete 2019 RAM36 source fixture and its published fit.
