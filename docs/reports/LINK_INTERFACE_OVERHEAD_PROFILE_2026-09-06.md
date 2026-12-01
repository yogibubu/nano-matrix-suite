# LINK interface-overhead profiling

## Scope

This audit separates the cost of coordinate construction from the cost of
crossing an external electronic-structure process boundary.  The existing
SMITH profiling report already quantifies ORACLE preprocessing, SONIC/SMITH
construction, and analytic Wilson-matrix construction.  It does not quantify
the repeated external-process boundary used by Gaussian through LINK.

## Existing construction timings

The previously recorded one-thread ARM64 measurements give the following
complete construction times:

| system | ORACLE preprocessing (s) | SONIC/SMITH build (s) | analytic B (s) | total (s) |
|---|---:|---:|---:|---:|
| pagodane | 0.191 | 0.180 | 0.0055 | 0.376 |
| ferrocene | 0.254 | 1.570 | 0.0154 | 1.840 |
| C60 | 1.337 | 2.909 | 0.0392 | 4.296 |

These values show that SONIC construction is measurable and independently
quantified, but it is not the missing explanation for the repeated timing
difference observed in small Gaussian optimizations.

## Process-startup baseline

Five fresh-process measurements on the local ARM64 machine gave:

| operation | mean (ms) | range (ms) |
|---|---:|---:|
| import MATRIX CLI | 32.486 | 31.755--33.788 |
| construct ORACLE CLI | 54.149 | 53.054--55.521 |
| construct Keymaker CLI | 34.404 | 33.932--34.727 |

These are startup baselines only.  They are not substituted for the Gaussian
process-boundary measurement because they do not include Gaussian input
serialization, checkpoint handling, SCF work, or result parsing.

## Required controlled measurement

The publication-grade breakdown will time, for each matched geometry step:

1. input serialization and checkpoint preparation;
2. external-process startup;
3. Gaussian wall time;
4. output parsing and density/gradient promotion;
5. checkpoint/result transfer and LINK bookkeeping.

The interface contribution will be reported as

\[
t_{\rm interface}=t_{\rm iteration}-t_{\rm Gaussian},
\]

with the process-start and data-transfer components reported separately when
the instrumentation is available.  Until this controlled run is completed,
the manuscript should retain the statement that the existing records support
the process-boundary attribution but do not resolve its individual components.

## Controlled ammonia measurement

A fresh Keymaker project was run on ORACLE with PBE0/def2-SVP, GDV, SONIC
coordinates, 16 threads, 32 GB, and a one-second status poll.  The run
converged in three electronic evaluations.  The local interface trace measured
the following wall-time stages:

| stage | elapsed from launch (s) |
|---|---:|
| remote root resolved | 0.924 |
| remote job and input prepared | 2.590 |
| basis uploaded | 5.022 |
| remote process submitted | 6.725 |
| process first observed running | 7.582 |
| process reported finished | 11.372 |
| run directory fetched | 21.581 |
| optimized geometry fetched | 22.460 |
| logs fetched | 24.880 |

The three remote Gaussian point logs were created at approximately 0.774,
0.766, and 0.798 s after their corresponding input files, for a summed
electronic-structure time of about 2.34 s.  The complete remote execution
interval, from submission to the final optimization log, was about 4.6 s;
the remaining roughly 2.3 s comprises remote initialization, LINK bookkeeping,
and inter-process handling.  The local post-processing and artifact retrieval
added about 13.5 s in this deliberately conservative SSH/SCP workflow.

This control therefore supports the central interpretation: SONIC construction
is not the dominant small-system penalty, while the external process and
artifact boundary is measurable.  The values are a single controlled case,
not universal constants; larger systems and different filesystems will change
the absolute transfer and startup terms.
