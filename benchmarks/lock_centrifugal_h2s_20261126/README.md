# Molecular tensor-to-spectrum control on H2S

`replay.py reference output` runs only on a verified compute host. It reads the
unchanged archived rectilinear and curvilinear H2S tensors and compares the
ground state and bending fundamental at Taylor order 6 and angular order 8.
Source identities and field hashes are in comparison.json. No electronic
calculation or new molecular field is needed.

The native path uses `centrifugal_metric_vertices`, the existing TRINITY ladder
producer for potential terms, `centrifugal_coefficients_from_ladders` with its
sparse backend, `reduce_watson_a_series`, and the native rotational Hamiltonian.
The baseline is the unchanged centrifugal standalone developed in the other
chat, including its independent tensor assembler and rotational contact code.
The sparse contraction algorithm is shared and reused, not an independent
proof of its algebra. Inputs, signs, units, tensor assembly, native contact
reduction and rotational matrices are checked end to end.

For comparison with conventional constants the five signed native quartic
multipliers are negated; sextic and octic signs are unchanged. All 21 constants
for each of the four coordinate/state combinations agree within
1.79e-17 cm^-1. Independently assembled rotational matrices give levels at
J=0,1,2,5,10 within 0.049 Hz. The raw contraction checkpoints remain remote;
the replay checks field/order identities before reusing its coefficient cache.

The optional sparse backend reuses the already optimized standalone
reachability, sparse products, angular batching and atomic checkpoint stages.
They are now encapsulated in a per-request object with no mutable global
Taylor/angular orders. The existing recursive backend remains available for
small algebraic controls and arbitrary bare vertex tests. The sparse backend
is for the physical Taylor expansion with a scalar leading rotor, P>=2.
Its workspace budget controls sparse-product temporaries, not total RSS.
