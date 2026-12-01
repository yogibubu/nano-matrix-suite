# LOCK 0.1.0rc8 release candidate

## Scope

This candidate freezes the complete installed LOCK implementation, its native
C++17 extension, public artifact contracts, accepted BELGI and RAM36 results,
restart state, cross-program examples, and JCP manuscript sources.  WMS-Rot
remains the reduced browser edition; this candidate concerns the installed
`matrix lock` tool.

The machine-readable identity is
`docs/releases/lock-0.1.0rc8-manifest.json`.  The manifest contains the size
and SHA-256 digest of every frozen item and a digest of the ordered artifact
set.  Regenerate it only when intentionally preparing a new candidate:

```bash
python tools/validation/freeze_lock_release_candidate.py
```

Verify an unchanged candidate with:

```bash
python tools/validation/freeze_lock_release_candidate.py --check
```

## Numerical gates

| Gate | Frozen result | Acceptance |
| --- | ---: | ---: |
| 2-methylfuran line count | 17,894 | complete |
| Maximum rotational quantum number | 70 | 70 |
| LOCK minus BELGI RMS | 0.467561 kHz | no more than 0.5 kHz |
| RAM fit rank | 21/21 | full rank |
| CH3SH frequencies/components | 23,310 / 27,279 | complete public set |
| CH3SH validation RMS | 0.116635 MHz | no more than 0.35 MHz |
| RAM36 fit rank | 124/124 | full rank |
| Scientific qualification suite | version 4 passed | pass |

The BELGI threshold is the 0.5 kHz resolution of the public calculated
frequencies.  It establishes equivalence for this published BELGI-Cs data set
and operator model.  The CH3SH number measures reconstruction of the
distributed RAM36 calculation from public rounded information; it is not an
experimental standard deviation.

## Build and portability contract

`matrix-rovib==0.1.0rc8` requires Python 3.11 or later.  A standard wheel build
must compile `matrix_rovib._lock_native` as C++17 and the resulting wheel must
contain the shared library.  The LOCK workflow builds and inspects the wheel,
runs the complete unit and scientific gates, executes the full J=70 RAM
qualification on both `ubuntu-latest` and `macos-14`, and preserves the wheels
and JSON reports as workflow artifacts.

The pre-freeze implementation passed both hosted jobs in GitHub Actions run
38933254991.  The final candidate workflow is recorded with the candidate tag
and must pass before the tag is used for a manuscript submission.

The October 18 increment adds the positive full-metric confined discretization,
the 6830-component DME observed archive, the molecular manifold domain gate,
and the predictive-uncertainty audit.  The confined-metric benchmark passes on
Mac Studio arm64 at 7766 and Oracle Linux x86-64 at 3910 eight-vector actions per second;
both have a 1.82e-12 MHz Hermiticity defect and positive kinetic spectrum.
The Linux host also passes the focused manifold and DME archive tests.  The
same executable benchmark is part of the Linux and macOS workflow; a hosted CI
result is still required before release because this increment has deliberately
not been pushed.

## Scientific boundary of the candidate

The candidate demonstrates complete one-top BELGI-Cs equivalence at public
frequency resolution, the complete public CH3SH RAM36 operator registry and
fit, multiple LAM coordinates, multiple nuclear quadrupoles, electron spin,
hyperfine intensities, external-field limits, and contracted rovibronic
Hamiltonians.  The individual capabilities have analytic, numerical, or
literature qualifications.

The following claims remain outside this candidate:

1. native CH3O transition-frequency parity after CALPGM block and
   line-assignment integration;
2. one experimental global fit combining multiple LAM coordinates,
   non-Abelian symmetry, electron spin, several nuclear spins, and intensities;
3. general non-collinear electric and magnetic fields, which mix fixed-MF
   blocks;
4. native reproduction of the 6830 observed DME components with an
   ERHAM-complete multiple-rotor operator expansion;
5. a blind measurement-level prediction from QM surfaces and tensors followed
   by a global experimental refinement on a data set large enough to test
   transferability.
