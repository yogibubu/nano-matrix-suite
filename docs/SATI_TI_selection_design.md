# SATI: general high-class TI selection

## Production path

Use canonical **valence ESALCs** for finite changes of electronic-state geometry:

```python
from matrix_smith import build_vibronic_esalc_chart
from matrix_trinity import harmonic_vibronic_ti

chart = build_vibronic_esalc_chart("molecule.xyzin")
# Transform the electronic force fields and properties in this same chart.
result = harmonic_vibronic_ti(
    model, selection="adaptive", target_fraction=0.99,
    maximum_final_quanta=128, maximum_class=len(model.final_frequencies_cm),
    maximum_states=14_000_000, maximum_transitions=14_000_000,
    maximum_integrals=18_000_000, line_format="columns", workers=2,
)
```

The numerical budgets are user controls, not molecule-specific constants. The
original `selection="enumerate"` remains a small-system reference. Adaptive
selection defaults to no two-mode class cap. `line_format="columns"` avoids
millions of Python record dictionaries; do not also duplicate these arrays as
JSON when a binary scientific artifact is appropriate.

The vibronic ESALC factory reuses the existing SMITH construction **before
frozen Cartesian SOOP materialization**, retains chemical coordinate families,
and checks that explicit torsional GICs preserve independent bridge-rotor
motions. Frozen SOOP rows are local Cartesian directions and must not silently
stand in for curvilinear coordinates between different minima. Gaussian
 ingestion rejects that extrapolation by default. An explicit
`allow_frozen_cartesian_chart=True` is available for a declared diagnostic
Cartesian approximation.

A full-pool SVD/delocalized chart is an explicit diagnostic comparator. It is
not the production replacement for ESALCs, nor evidence that symmetry adaptation
is inferior. The p-terphenyl audit found four retained dihedrals per inter-ring
bond and two independent rotor directions at both minima. Valence ESALC and
full-pool DIC recover 73.80% and 74.30% in the same 100000-transition diagnostic;
the much lower frozen-SOOP result compared **different primitive functions**.
Rebasing the same ESALCs changes the sampled correlation by less than 7e-12.

## Selection and exact evaluation

1. Thermally purify the real FC Gaussian by scaling initial creation variables
   by the square roots of Boltzmann factors.
2. Compute exact Gaussian C1/C2 number marginals. Mixed pairs use four-index
   Hermite recurrences or padded Cauchy/FFT coefficient extraction. Pure pairs
   need only amplitude tables. HT creation neighbors supplement this guide.
3. Build a maximum-correlation spanning tree and conditional proposal. This is
   not the full physical occupation probability. Max-product subtree messages
   give MAP completions and nonnegative deviation costs.
4. Visit the proposal in compiled best-first order with lazy append iterators
   and disjoint prefixes. There is no weak-parent amplitude pruning.
5. Evaluate every visited FC/HT matrix element using the full coupled Gaussian.
   A compiled iterative recurrence caches amplitudes under packed multiword
   keys. All words are compared after hashing: collisions cannot alias states.
   Removing a least-occupied mode first improves overtone reuse. Dependency
   edges are contracted immediately rather than stored indefinitely.
6. Stop using the **reported positive strength** divided by its exact harmonic
   sum rule. Report the absolute omission bound, class contributions, thermal
   population and exhausted budgets. Do not renormalize the retained result.

A proposal cutoff or priority is not a rigorous bound on the strength in a
branch. The exact global sum rule supplies the a posteriori certificate.
Signed optical spectra now use the same conditional traversal and packed
cache through `harmonic_operator_spectrum(..., selection="adaptive")` and all
five native ECD/CPL/MCD/TPA/TPCD workflows. The guide includes the creation
neighbors of **every complex operator channel**, including pure HT channels.
For a bank O and a Hermitian form W, convergence uses the positive bank norm
N = sum_if p_i ||O_if||^2. The absolute omission bound for each signed observable
is ||W||_2 (N_exact - N_retained). Canceling signed totals never determine
convergence. A 99% bank target is not a relative 1% error guarantee for a weak,
strongly canceling observable: inspect its absolute bound. TI/TD cross-correlation
tests verify that bound at nonzero times. No spectra are clipped or renormalized.

## Disk checkpoint and restart

Both adaptive ordinary-dipole TI and complex optical banks accept:

```python
controls = dict(
    selection="adaptive", target_fraction=.99,
    checkpoint_path="calculation.ti.npz",
    maximum_states=100_000, maximum_transitions=100_000,
    maximum_integrals=500_000,
)
first = harmonic_vibronic_ti(model, line_format="columns", **controls)
# Continue with more work allowed; previously evaluated states are retained.
controls.update(resume=True, maximum_states=500_000,
                maximum_transitions=500_000, maximum_integrals=2_000_000)
continued = harmonic_vibronic_ti(model, line_format="columns", **controls)
```

The same controls belong in `ti` for native vibronic JSON requests or `controls`
for native optical requests. A resume may change budgets, workers, batch size,
checkpoint intervals and target fraction. It must preserve the Hamiltonian,
operators, temperature, direction, quantum/class domain and, for ordinary
dipoles, strength floor/output format. Expanding the physical occupation domain
requires a new run. Budgets must accommodate the saved visited-state count and
cached integrals.

Archives contain the conditional proposal and heap, prefix ancestry, full-key
recurrence cache and values, accumulated transitions/totals and any pending
states left by cache exhaustion. Restart loads the stored proposal; it does
not recompute its Gaussian marginals. Pending states are retried before visiting
new candidates. Increasing a cache budget therefore cannot silently skip them.
At a fixed evaluated prefix, transition values and identities are unchanged.
A different batch partition can overshoot a requested target by a different
number of transitions; both runs retain their actual certified omission bounds.

The versioned NPZ archive contains numeric arrays and JSON metadata, never
pickled Python objects. SHA256 fingerprints protect model identity and array
integrity. Each write uses a temporary file in the destination directory,
flush/fsync and atomic replacement. A failed write leaves the previous complete
checkpoint intact. An existing file requires explicit `resume=True`; it is not
silently overwritten. One active calculation must own each checkpoint path.

Periodic writes are checked every `checkpoint_interval_batches` (default 10),
and occur only after `checkpoint_interval_seconds` (default 60) has elapsed.
A normal return always saves the final state, including budget exhaustion.
After a hard interruption, resume uses the last complete checkpoint, so work
since that snapshot may be repeated. Save duration and archive size scale with
the retained transitions/cache; use column output for large calculations.
Set the seconds interval to zero only when every scheduled batch must be saved.
TD does not enumerate occupation states and does not use this TI checkpoint.

## Qualified molecular evidence

`docs/reports/sati_tutorial_20261020/` contains the supplied force fields,
canonical charts, source hashes, compact absolute profiles and independent TD
checks. All 66 anthracene and 90 p-terphenyl modes are included. Molecular TI is
qualified at 0 K; TD includes thermal populations at 0 and 300 K.

- Anthracene local-minima FC: 99.017% recovered in 8192 transitions, class 7.
- p-Terphenyl generalized vertical FC/HT: 98.930% recovered in 10182656
  transitions, class 11; about 217 s computation on Apple M3 Pro.
- The agreed presentation is **99%, rounded**, accepting at least 98.6% for
  these examples. Exact fractions and omission bounds remain in JSON. This
  presentation rule does not alter the solver's `target_fraction` semantics.
- Same-window TD refinement from 0.25 to 0.125 fs gives relative integrated
  differences below 1e-12 for these final ESALC models at 300 K.
- Unbinned selected TI correlations at nonzero times obey the independent full
  TD omission bound. All spectra preserve absolute missing intensity.

This does not qualify the different p-terphenyl adiabatic model or torsional
anharmonicity. It is not a same-input executable timing against FCclasses/GDV.
The TD engine has no excitation-class truncation.

## Relation to existing methods

FCclasses3 and Gaussian L718 organize overtone/C1/C2 reference calculations and
higher excitation classes. SATI instead uses reduced Gaussian marginals and a
conditional proposal tree. In either case a C2 guide must not be confused with
a two-mode excitation limit. Gruner/Brumer and Ruhoff address reusable overlap
recurrences; recurrence caching and candidate selection solve different costs.
Jankowiak et al. derive rigorous local batch-prescreening bounds. SATI's current
selector uses a global a posteriori certificate and does **not** implement those
local bounds. No proprietary L718 source is copied.

Primary sources:

- Santoro et al., JCP 126, 084509 (2007), [10.1063/1.2437197](https://doi.org/10.1063/1.2437197).
- Cerezo and Santoro, JCC 44, 626–643 (2023), [10.1002/jcc.27027](https://doi.org/10.1002/jcc.27027).
- Dodonov et al., PRA 50, 813 (1994), [10.1103/PhysRevA.50.813](https://doi.org/10.1103/PhysRevA.50.813).
- Gruner and Brumer, CPL 138, 310–314 (1987), [10.1016/0009-2614(87)80389-5](https://doi.org/10.1016/0009-2614(87)80389-5).
- Ruhoff, Chem. Phys. 186, 355–374 (1994), [10.1016/0301-0104(94)00173-1](https://doi.org/10.1016/0301-0104(94)00173-1).
- Jankowiak et al., JCP 127, 234101 (2007), [10.1063/1.2805398](https://doi.org/10.1063/1.2805398).
