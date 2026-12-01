# NWChem–LINK qualification, 14 September 2026

Commit under test: `6c2cf12e` (`Integrate NWChem through KeyMaker and LINK`).
No GitHub push was used. The same commit was transferred directly to the
active ORACLE checkout; two pre-existing uncommitted ORACLE changes were
preserved and reapplied.

## Complete optimizations on Apple Silicon

Both calculations traversed ORACLE perception, SMITH construction, Keymaker
plan staging and authorization, LINK/SYCART optimization and NWChem 7.2.3.
They used SCF/STO-3G, one MPI process, one thread and the normal LINK
convergence profile.

| System | LINK steps | E/G evaluations | End-to-end / s | NWChem / s | LINK overhead / s | Final energy / Eh |
|---|---:|---:|---:|---:|---:|---:|
| Distorted H2O | 8 | 8 | 11.50 | 9.19 | 0.025 | -74.965901183191 |
| Distorted benzene | 8 | 8 | 28.55 | 26.69 | 0.038 | -227.891359188555 |

Every point after the initial evaluation identifies the last accepted NWChem
database as `restart_source_role=accepted_point`.

## MPI and restart isolation on ORACLE

The same benzene gradient was evaluated three times for every condition after
an excluded warm-up. Each MPI rank used one thread. Values are median wall
times in seconds.

| MPI processes | No restart / s | Accepted-point restart / s | Restart speed-up |
|---:|---:|---:|---:|
| 1 | 6.116 | 2.505 | 2.44x |
| 2 | 5.475 | 2.229 | 2.46x |
| 4 | 4.603 | 2.076 | 2.22x |

Four MPI processes are fastest for this small test, but restart reuse is the
larger effect. These numbers qualify routing and restart behavior on the named
architecture; they are not a general NWChem scaling claim.

## Automated coverage

The validated source state also passed 360 LINK/NWChem integration tests, 209
optimizer tests and the 245-test CI core gate. The optional real-backend test
covers two-process MPI SCF, accepted-point restart, open-shell SCF, DFT and MP2
on the local installation and was repeated successfully on ORACLE.
