# Ferrocene vertical-Hessian pair

The formatted checkpoints contain RHF/def2-SVP and B3LYP-D3BJ/def2-SVP
vertical Hessians at the same idealized staggered `D5d` geometry distributed
with MATRIX.  Ferrocene is a closed-shell singlet; this fixture probes
transition-metal and multicentre Fe--Cp topology, not open-shell behavior.

The B3LYP Hessian has one imaginary soft Cp-rotation frequency (-63 cm-1), so
the pair is deliberately a representation-scope demonstrator rather than a
frequency benchmark.  SONIC builds 57 nonredundant coordinates, includes all
ten Fe--C stretches, and retains compatible diagonal signs across the pair.
