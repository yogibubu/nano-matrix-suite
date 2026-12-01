# Transition-state validation

`validate_transition_state_summary` checks LINK output in three stages:
convergence, exactly one imaginary frequency below the configured cutoff, and
IRC verification. A candidate with two imaginary modes is explicitly rejected
as a higher-order saddle, while a converged minimum is rejected as not a
first-order saddle.
