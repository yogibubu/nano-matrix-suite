# ORACLE public API

New integrations should import the perception entry points from
`matrix_oracle.facade`. The historical `matrix_oracle` exports remain supported
for compatibility. The facade owns no scientific implementation: it only
exposes the stable API in `api.py`.

Ownership is described by `matrix_oracle.layers`: matrix-chem owns perception,
ORACLE owns persistent state and reports, while command modules own external
integration. The descriptor is informational and does not introduce a second
execution path.
