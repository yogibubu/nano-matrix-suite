# Keymaker sparse ZAFF coupling fit protocol v1

This protocol starts from the approved diagonal harmonic fit and adds exactly
one primitive coupling per iteration.  The ordinary-mode frequency RMS is
constrained to at most 5 cm-1 while the fit preferentially improves assigned
mass-weighted normal-mode overlap.  The calculation stops at overlap 0.85 or
after 20 retained couplings.  Every intermediate point is retained as a
Pareto audit; no anharmonic parameter is changed.

The canonical executable manifest is installed as
`matrix_core/data/keymaker_protocols/zaff-sparse-coupling-fit.v1.json`; this
directory contains explanatory material only.
