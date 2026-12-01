# Native harmonic vibronic optimization, 20 October 2026

Implemented compiled combinatorial state selection, shared topological Hermite
recurrences and GIL-free parallel transition amplitudes. TD uses four HT solve
columns, exact vacuum elimination, bounded parallel chunks with single-thread
BLAS, and batched Hermitian PocketFFT. Explicit AH/AS/ASF/VH/VG/VGF/gVH models
use the native common ESALC/GF fields, with either reference state.

Qualification: 26 focused tests; 782 tests in the broader existing regression
passed in 54.53 s. No remote jobs, Gaussian executions, commits or pushes.
`request.json`/`result.json` reproduce the two-mode native-field example.
`provenance.json` hashes the source files; `benchmark.py` reruns bounded synthetic
comparisons against the archived pre-optimization Python implementation.

Median of three warmed runs on this 12-CPU arm64 host: TI 2.52–2.86 times faster
with four workers (8/12 modes); TD 1.07–2.61 times faster (20/40 modes, 0/300 K).
Some small cases are faster with one worker. Three-component Hermitian FFT at
length 131072 is 3.93 times faster than three full complex NumPy transforms.
The extra speedup from workers alone is much smaller for the TI cases because
shared DAG construction and result dictionaries remain serial. This is stated
explicitly, not hidden by the compiled-kernel speedup. Complete timings,
errors, runtime versions and baseline hashes are in `benchmark.json`.
These measurements do not establish superiority to l718 or FCclasses.

## Useful external methods and remaining distinctions

The native l718 source and keyword guide were inspected locally; no proprietary
source is included. They expose harmonic model choices, class prescreening,
reduced spaces, thermal/state-selected populations, chiral spectroscopy,
resonance Raman and phase handling. Their presence is not a claim that each
method has been independently verified or ported here.

Primary references inspected online:

- FCclasses3 (Cerezo and Santoro), https://doi.org/10.1002/jcc.27027:
  internal-coordinate model construction, projectors, TI/TD and spectroscopy families.
- Baiardi, Bloino and Barone, https://doi.org/10.1021/ct400450k:
  harmonic thermal FC/HT TD spectra.
- Jankowiak, Stuber and Berger, https://doi.org/10.1063/1.2805398:
  rigorous FC prescreening bounds, useful for a future certified TI selector.
- The Walrus official algorithms, https://the-walrus.readthedocs.io/en/latest/algorithms.html:
  normalized Hermite/loop-hafnian alternatives for independently checking sparse
  high-excitation overlaps; they do not eliminate exponential state-space growth.
- ezFCF official manual, https://iopenshell.usc.edu/downloads/ezFCF_manual.pdf:
  parallel-mode and Duschinsky limits as independent reference calculations.
- Rodriguez-Garcia et al., https://doi.org/10.1063/1.2209676:
  VSCF/VCI wavefunction contraction, relevant to the later SAM extension.
- Hagedorn wavepacket work, https://arxiv.org/abs/2403.00577:
  emission from selected vibrational states, relevant to later TD extensions.

Priority after the harmonic increment: certified pre-evaluation state screening,
metric-aware SAM/LAM separation, then actual anharmonic wavefunction/dipole
contraction. Current TI only limits classes/quanta and applies the output
intensity floor after evaluation. No claim of implementing the cited rigorous
prescreening, general anharmonic spectra, Raman, chiral spectra or nonradiative
rates is made. Internal coordinates and harmonic model families are established
prior art; automatic native ESALC construction and coherent property transport
are the integration contribution to substantiate on molecular applications.
