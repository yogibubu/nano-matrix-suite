# H13COOCH3 line-strength qualification

This example compares LOCK's temperature-independent asymmetric-top line
strengths with the public line strengths in VizieR catalog
`J/ApJS/190/315`, table 3.  The archived source is the byte-identical VizieR
table compressed reproducibly with `gzip -n`; its uncompressed SHA-256 is
recorded in the report.

The selection is fixed by spectroscopic labels: unblended `vt=0` A-species
lines with explicit states and `J <= 12`.  No intensity parameter is fitted.
The reported median ratio checks the normalization convention.  The
correlation and robust residual statistics test transition moments; remaining
high-K differences are expected because the reference uses full BELGI/RAM
wavefunctions whereas this control deliberately uses only the published
principal-axis constants and dipole components.

Run from the repository root:

```console
python examples/lock/h13cooch3_intensity/validate.py
```
