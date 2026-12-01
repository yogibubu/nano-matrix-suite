# Transition-state search

`run_link_transition_state_search` launches the resident LINK optimizer with
MATRIX-GFN2, Cartesian coordinates, a GFN2 initial Hessian, and
`stationary-point=transition-state`. The output must still be checked for a
single imaginary frequency and then passed to IRC validation.
