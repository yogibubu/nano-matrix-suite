# ZAFF validation protocols

This directory retains protocol descriptions and reproducible inputs only.
Generated scientific results and validation drivers whose QM source data are
no longer distributed with MATRIX have been removed.

The maintained protocol families are:

- `formylglycinamide/`: formylglycinamide validation notes;
- `glycine_anharmonic/`: glycine anharmonic protocol notes;
- `lcb25_leave_one_out/`: historical leave-one-out protocol description;
- `ring_puckering/`: ring-puckering protocol and oxane notes;
- `saccharin/`: saccharin validation notes.

Executable regression coverage for the current ZAFF implementation lives in
`tests/` and uses self-contained fixtures. The production ARCHITECT/ZAFF
protocol is defined in `docs/architecture/ARCHITECT_ZAFF_FORCE_FIELD_PROTOCOL.md`.
