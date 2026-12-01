# MATRIX hardware backends

MATRIX uses one code base and selects numerical kernels at runtime.  The
NumPy CPU implementation in double precision is always the scientific
reference and is available on every supported machine.

The default policy is:

```bash
export MATRIX_DEVICE=auto
export MATRIX_GPU_MIN_BATCH=512
export MATRIX_GPU_VALIDATE=1
export MATRIX_NEURAL_ENGINE=auto
export MATRIX_NEURAL_ENGINE_VALIDATE=1
```

`MATRIX_DEVICE` accepts `auto`, `cpu`, `mps`, or `cuda`.  Automatic selection
uses a GPU only when the requested kernel has a validated implementation and
the workload exceeds `MATRIX_GPU_MIN_BATCH`.  An unavailable backend, an
unsupported precision, or a runtime failure falls back to CPU unless
`MATRIX_DEVICE_STRICT=1` is set.

Apple MPS currently provides `float32`, not the `float64` reference precision.
MATRIX therefore uses MPS only for explicitly mixed-precision workloads, such
as batched ZAFF energy/gradient screening.  Hessians, force-field fitting, GF,
and final rovibrational quantities remain on CPU in `float64`.  CUDA devices
may run eligible double-precision kernels when available.

Apple Neural Engine support is a distinct Core ML inference path. It is
reported as the `ane` backend and enabled by `MATRIX_NEURAL_ENGINE=auto`; use
`off` to disable it or `required` to reject CPU fallback. Core ML is loaded
with `ComputeUnit.ALL`, allowing its partitioner to use the Neural Engine for
compatible converted neural-network layers. These predictions retain CPU
validation because ANE execution is normally float16. The Neural Engine is
never offered to arbitrary NumPy/SciPy kernels and therefore does not alter
Hessians, GF matrices, force constants, fitting or other float64 results.

The first MPS call initializes and compiles Metal kernels and can therefore be
slower than CPU.  The automatic threshold is deliberately conservative and is
intended for repeated scan/SENTINEL batches; one-off or smaller calculations
stay on the Accelerate-backed NumPy path.

Mixed-precision ZAFF batches validate three representative points against the
CPU implementation by default.  A validation error above
`MATRIX_GPU_ENERGY_TOLERANCE` (default `5e-6` hartree) or
`MATRIX_GPU_GRADIENT_TOLERANCE` (default `5e-5` hartree/bohr) causes the entire
batch to be recomputed on CPU.  Every evaluation records backend, device,
precision, validation errors, and any fallback reason.

Inspect the active machine with:

```bash
python -m matrix_architect backend
python -m matrix_architect backend --json
```

Install the optional Torch runtime for MIFUNE's CUDA/MPS electrostatic
surrogate with:

```bash
python -m pip install -e 'packages/matrix-mifune[gpu]'
```

The same tests can run with Torch's CPU device to validate the mixed-precision
surrogate/correction contract on development machines without a GPU.

This design prevents machine-specific MATRIX variants: mac-studio can use its
MPS GPU and 32-core Neural Engine where appropriate, while machines without
either accelerator execute the same API through the current CPU code.

## Ahead-of-time compiled CPU kernels

Dense linear algebra already dispatches to compiled BLAS/LAPACK libraries.
Numerically dominant MATRIX-specific loops follow the same reference/backend
contract. The public API and the NumPy/Python implementation remain unchanged;
an optional extension is selected at runtime with:

```bash
export MATRIX_NUMERICAL_BACKEND=auto  # auto, python, or compiled
export MATRIX_NATIVE_MIN_WORK=2
```

An unavailable extension falls back to Python. Setting
`MATRIX_NUMERICAL_BACKEND_STRICT=1` instead makes an explicitly requested
compiled backend fail closed. Release wheels never use `-march=native`;
architecture-specific instructions must be selected at runtime.

The first pilot is the direct Gaussian-electrostatic ZAFF kernel. It provides
separate float64 implementations for energy, energy plus analytic gradient,
and analytic Hessian-vector products. The extension releases the Python GIL,
so independent evaluations can run concurrently even though this first
portable implementation is serial internally.

The same extension also owns cutoff-list kernels for Gaussian penetration,
the undamped Exp-PE short-range field, Morse stretching, and the
bond-order-damped angular and torsional field. The local valence kernel uses
analytic directional jets directly in each Cartesian support, including all
radial/angular and radial/torsional couplings. It therefore avoids temporary
Wilson matrices while exposing independent energy, energy-plus-gradient, and
Hessian-vector contracts. Repeated FMM
evaluations pass unfiltered Verlet candidates directly to these kernels; the
exact physical cutoff or pair-specific Gaussian significance test is applied
inside compiled code.

MIFUNE uses a separate optional C++17 extension for the rigid-body and
adaptive-resolution operations repeated at every dynamics step. It
reconstructs atomic coordinates from centers and quaternions, reduces atomic
gradients to molecular forces and torques, and evaluates minimum
solvent--solute site distances without materializing the quadratic distance
tensor. These kernels share the global backend selector and retain NumPy
reference implementations for parity and fallback.

The polarizable QEq/SQE response retains its variational functional but can
eliminate redundant pair-flow variables through an exact site-space Schur
solve. `MATRIX_QEQ_SOLVER=auto|flow|site` controls explicit user-supplied
channels. Transferable complete-graph fields use a stronger implicit form:
pair hardnesses, switches, reference biases and their first and second
directional derivatives are regenerated in bounded chunks, and flows are
eliminated without ever materializing the complete incidence matrix. The
persistent metadata and auxiliary working storage are therefore linear in the
number of sites, while the logical all-pair, topology-free functional is
unchanged. Large-site Coulomb matrix-vector products use FMM; local Gaussian
corrections use the compiled pair kernel.

Molecular graph perception follows the same policy. For small and medium
systems a C++17 float64 kernel fuses continuous coordination, Pyykkö-radius
interpolation, connectivity filtering, discrete graph construction, and the
deterministic chordless Horton minimum-cycle basis. The exact Python
implementation remains selectable and is used as the parity oracle.

Large-system candidate-pair screening may use Torch MPS or CUDA in tiles.
MPS produces only a conservative float32 candidate envelope; every accepted
pair and distance is certified again on the CPU in float64. CUDA performs the
screen in float64 when the device supports it. Irregular cycle-basis algebra
remains on the compiled CPU because it is a poor fit for GPU execution. Set
`MATRIX_TOPOLOGY_GPU_MIN_ATOMS` (default `1024`) to tune the crossover.
Unavailable GPU runtimes fall back to the cell-list CPU implementation.

Every target architecture must pass Python/compiled parity before release.
On a new host, build and verify with:

```bash
python3 -m pip install --no-deps --no-build-isolation \
  -e packages/matrix-numerics -e packages/matrix-zaff
python3 -m pytest -q tests/test_matrix_zaff_native.py
python3 tools/benchmarks/benchmark_zaff_native.py --atoms 384 --repeats 7
python3 tools/benchmarks/benchmark_zaff_local_terms.py --atoms 384 --repeats 7
python3 tools/benchmarks/benchmark_charge_response_storage.py
python3 -m pytest -q tests/test_matrix_chem_native_topology.py
python3 tools/benchmarks/benchmark_topology_backends.py
python3 -m pip install --no-deps --no-build-isolation -e packages/matrix-mifune
python3 -m pytest -q tests/test_matrix_mifune_native.py
python3 tools/benchmarks/benchmark_mifune_native.py
```

The required portability set is macOS ARM64 and x86-64, Linux ARM64 and
x86-64, and Windows x86-64. Correctness tolerances are shared; performance
baselines remain architecture-specific.
