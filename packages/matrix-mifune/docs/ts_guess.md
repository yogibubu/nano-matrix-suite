# Transition-state guesses from connectivity events

`build_transition_state_guess` converts a `BondOrderEvent` and its sampled
trajectory frame into a LINK-ready Cartesian geometry plus a normalized
reaction mode. `write_transition_state_guess` writes the XYZ seed and a mode
sidecar. This is a guess generator only; the resulting geometry must still be
optimized as a first-order saddle and validated by IRC.
