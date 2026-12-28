# Common conservative intermolecular fit

## Scope and fixed inputs

`refine_common_capture_metric.py` fits existing Cartesian energy/gradient
observations. It never requests an electronic calculation. The molecular graph,
fragment membership, charge-site maps, training/control roles, and electronic
reference records are fixed inputs. Identical rules apply to every system.

The physical mean is the independent mapped Exp-PE/Gaussian charge-flow field,
with the existing double-exponential option. Charge sites are fixed during a
fit and during subsequent pivot optimization. Any explicit site relocation
requires a new fit and qualification.

## Common functional family

One scalar Hermite residual supplies both energy and forces. It uses every
interfragment nuclear distance, exact fragment permutation symmetry, and the
resident Gaussian/Matern-5/2 covariance. A physical-distance envelope decays
as R^-8; every envelope and coordinate derivative enters the force.

The finite curvilinear family uses R, R^-1 and R^-4 distance features. Feature
scales are computed from training geometries and tied on exact symmetry
orbits. Length multipliers, covariance mixture and diagonal regularization
are optimized with the same bounds and finite evaluation budget for all
systems. There are no reaction-name branches or hand-selected interactions.

The nonlinear-target body-frame chart is also available for diagnostics. Its
frame is selected by maximum triangle area; partner shape uses all partner
atoms. Target orthogonal operations and partner permutations are generated
from exact isolated-fragment symmetries. Cartesian components share metric
lengths, preserving those operations exactly.

## Selection and gates

The score deletes a complete configuration, including its energy and every
retained gradient component. The physical means are fitted to the outer
training set, so this is conditional residual cross-validation rather than an
unbiased leave-one-out estimate of the entire physical-plus-residual fit.
Only training-admissible candidates enter final selection. The coordinate
family is selected by the lowest training score, never by control errors.

After coordinate selection, the native bounded physical fitter can refine
the physical mean jointly with the Hermite residual. For a fixed covariance,
complete-configuration deletion is a linear operator on the residual targets.
Applying that operator inside `fit_pair_observations` eliminates the Hermite
coefficients analytically at each physical-parameter step. This changes neither
the physical functional form nor its charge and positivity constraints.
Optimizer termination is recorded explicitly; a budget limit is not reported
as convergence. Continuation uses the saved parameter checkpoint and the same
objective, bounds, tolerances and observations.

All original controls are retained. The energy and maximum projected-gradient
gates are both 1e-4 in atomic units on **every** training and control geometry.
Controls reused during method development are identified as a reused
qualification set, not a new blind test. A failed gate leaves the field a
candidate and prohibits production capture.

Independent checks include off-design Cartesian energy/force differentiation,
rigid-motion energy/force covariance, net force/torque, model serialization and
checkpoint replay. Saved-observation accuracy alone does not establish full
physical-domain qualification. Production capture still requires the BANE
qualified entry point and its domain, shape and tail checks.

## Reproduction and restart

The request fingerprints the exact observations, coordinates, physical means,
driver and numerical owners. It records all training/control identifiers,
symmetries, scales, parameter bounds and evaluation budgets. A changed request
is rejected. Every optimizer start checkpoints its parameters and evaluation
count; finished starts are reused without repeating their optimization.

Run the numerical work only on the permitted, verified compute host. The
driver verifies MAC-STUDIO before importing the numerical fitting backend.
The tested environment is Apple M3 Ultra, 32 CPU cores, 512 GiB RAM; Python
3.12.13, NumPy 2.3.5, SciPy 1.18.0 and PyTorch 2.13.0. Each fit uses four CPU
threads and deterministic Torch operations.

```
python refine_common_capture_metric.py CASE.json DATASET --power -4
python refine_common_capture_metric.py CASE.json DATASET --power -1
python refine_common_capture_metric.py CASE.json DATASET --power 1
python finalize_common_capture_fit.py DATASET
```

The finalizer checks that all three searches finished, selects by training
score, independently replays the saved field, and writes a machine-readable
acceptance or rejection. Repeating a finished fit must preserve the model
bytes and predictions without new optimizer evaluations or electronic jobs.

The additive low-order Hermite and native Architect E/G neural fitters are
separate diagnostic comparisons. Additive kernels include every distance
subset through their declared order and follow [Duvenaud, Nickisch and
Rasmussen, NeurIPS 24 (2011), 226–234](https://papers.nips.cc/paper_files/paper/2011/hash/4c5bde74a8f110656874902f07378009-Abstract.html).
Neither diagnostic bypasses the common independent qualification gates.
