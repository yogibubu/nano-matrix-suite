# Replay two archived nano-MATRIX examples

Install the wheelhouse for your platform by following the [0.1.0rc9
installation guide](../../docs/releases/NANO_MATRIX_0.1.0rc9.md). With that
environment activated, run from the root of this checkout. Choose a new
output directory for each run.

```sh
python examples/released_replays/replay.py --output /tmp/nano-matrix-replay
```

The example writes the resolved KeyMaker request, the LOCK rovibrational lines
and summary, and an NPZ with the SPARKS lines. Both calculations reuse archived
numerical inputs. The examples require no electronic-structure backend.

### C++ runtime for the macOS ARM64 0.1.0rc9 wheels

These wheels link to the conda-forge C++ runtime used for the release build.
On a Mac without that runtime already available to the loader, use the
following command. The helper verifies the dependency checksum and places
the library in a private directory for this invocation.

```sh
runtime_lib=$(sh examples/released_replays/prepare-macos-runtime.sh "$(mktemp -d)/libcxx")
DYLD_LIBRARY_PATH="$runtime_lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
  python examples/released_replays/replay.py --output /tmp/nano-matrix-replay
```

## Formaldehyde through KeyMaker, TRINITY and LOCK

The input bundle preserves the model and signed transition moments from the
archived formaldehyde PCS2 coherent q4 thermal qualification. TRINITY supplied
the retained vibrational states and dipole matrices in a common normal Eckart
frame. The bundle records explicit Coriolis coupling and the two nuclear-spin
weights for each vibrational state. The original calculations and full
rotational domain were part of the Hot bands and cascades work.

| Input | Contents |
| --- | --- |
| [TRINITY bundle](formaldehyde/bundle/bundle.json) | Coordinate provenance and SHA-256 of the model and moments |
| [Model](formaldehyde/bundle/model.json) | Retained vibrational Hamiltonian, rotor constants and Coriolis operators |
| [Moments](formaldehyde/bundle/moments.npz) | Transition dipoles in debye and spin weights |
| [Request template](formaldehyde/request-template.json) | Temperature, rotational cutoff and the two line selectors |
| [Archived reference](formaldehyde/reference.json) | Selected intensity ratio from the archived calculation through J = 28 |

The driver resolves the bundle and output paths and records the local host in
the request. It then invokes the installed equivalent of
`matrix-keymaker --thermal-rovibrational formaldehyde-request.json`. KeyMaker
selects the thermal absorption protocol and LOCK contracts the archived
TRINITY model and moments through **J = 3** at **294.95 K**. This cutoff
includes both selected J = 2 to 3 lines. Their absorption ratio cancels the
finite-domain partition function common to both lines.

The expected ratio is **0.012629860717062657** with relative tolerance
**2 × 10⁻⁸** and absolute tolerance **1 × 10⁻¹¹**. Each selector must identify
exactly one line. The limited rotational domain is sufficient for this
regression and leaves the convergence of the absolute thermal spectrum to a
separate calculation.

## Water fixed-photon photoelectron lines with SPARKS

The SPARKS water fixed-photon archive supplies the [complex continuum
table](water/continuum.npz), the [harmonic nuclear transition
moments](water/nuclear.npz) and [the reference lines](water/reference-lines.npz).
The two inputs carry the same operator basis identifier and preserve the
relative phases between continuum and nuclear terms. The [settings](water/settings.json)
give a photon energy of **21.218 eV**, channel multiplicity **2** and residual
charge **+1**.

The expected output has **21 transitions**. The driver checks the open-channel
mask exactly and compares the electron energies in hartree, cross sections in
megabarns and dimensionless anisotropy `beta` with relative tolerance
**1 × 10⁻⁹** and absolute tolerance **2 × 10⁻¹⁰** in each reported unit.

The default command contracts the saved tables through the installed SPARKS
Python API. On a configured Oracle or Mac Studio compute host, pass
`--sparks-cli` to run the same replay through the KeyMaker production command.
For a direct SPARKS CLI replay from the repository root, use

```sh
matrix-keymaker --sparks-photoelectron \
  --continuum examples/released_replays/water/continuum.npz \
  --nuclear examples/released_replays/water/nuclear.npz \
  --photon-energies-ev 21.218 --channel-multiplicity 2 --residual-charge 1 \
  --output /tmp/nano-matrix-water-lines.npz
```

The [release replay workflow](../../.github/workflows/released-replays.yml)
installs the published wheels on Linux and macOS, verifies their SHA-256 and
runs the documented portable command. It also checks that the packages load
from that installation.
