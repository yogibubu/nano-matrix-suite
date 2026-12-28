# Explicitly authorized completion of canonical 3F12−

The user requested full cc-pVTZ-F12 for Si, Li, Be and Na on 23 December 2026.
The canonical `packages/matrix-qm/src/matrix_qm/basis_sets/3F12red.gbs` is
unchanged. These four absent elements are supplied separately and combined
in memory under the distinct label `3F12-extended`.

Sources: Basis Set Exchange, orbital cc-pVTZ-F12 **version 0**, retrieved
23 December 2026 in Gaussian94 and JSON formats. Both complete responses are
archived here. URLs:

- https://www.basissetexchange.org/api/basis/cc-pvtz-f12/format/gaussian94/?elements=3,4,11,14&version=0
- https://www.basissetexchange.org/api/basis/cc-pvtz-f12/format/json/?elements=3,4,11,14&version=0

The initial version=1 requests returned 404; no file from those failed requests
was used. Version 0 is explicitly recorded in both successful responses.

References: Si, Peterson, Adler and Werner, JCP 128, 084102 (2008),
DOI 10.1063/1.2831537; Li/Be/Na, Hill and Peterson, PCCP 12, 10460 (2010),
DOI 10.1039/C0CP00020E. No auxiliary basis or F12 correlation method is used:
these are orbital bases for the same all-electron PBE hybrid calculations.

`extended_3f12.load_and_verify` verifies file fingerprints and every contracted
function against the independent JSON representation. No f shell is removed:
Li/Be have 6s6p3d2f, Na/Si 7s7p4d2f contracted radial functions. Existing
canonical H/C/N/O/F/P/S/Cl blocks are preserved exactly. Gaussian contractions
use PySCF's standard parser and spherical functions.
