# SATI: ECD, CPL, MCD, TPA and TPCD

```sh
matrix sati optical examples/trinity/optical/ecd.json --out ecd-result.json
matrix sati optical examples/trinity/optical/cpl.json --out cpl-result.json
matrix sati optical examples/trinity/optical/mcd.json --out mcd-result.json
matrix sati optical examples/trinity/optical/tpa.json --out tpa-result.json
matrix sati optical examples/trinity/optical/tpcd.json --out tpcd-result.json
```

These are **synthetic one-mode examples**, not molecular predictions. Change
`controls.method` from `TI` to `TD` for an analytic harmonic thermal correlation
and Fourier spectrum, without enumeration of final vibrational states.
The native ESALC/GF models and their AH/AS/ASF/VH/VG/VGF/gVH choices are the same
as for ordinary SATI vibronic spectra. ESALC property derivatives and reference
points are transported into the **same** initial-state normal basis for every
tensor. No additional Cartesian normal-mode pipeline is introduced.

## Common operator engine

`harmonic_operator_spectrum(model, constants, forms, gradients=..., method=...)`
evaluates real Hermitian forms

\[
 S_j=\sum_{ab}O_a W^{(j)}_{ab}O_b^*,\qquad
 O_a(q)=c_a+\sum_r h_{ar}q_r.
\]

It retains complex amplitudes, all FC/HT cross terms, and signed observables.
TI uses one compiled shared Hermite recurrence cache and parallel amplitude
rows. TD shares each Gaussian factorization across all observables, uses an
exact QR factorization of projected HT right-hand sides, and parallel time
blocks under one BLAS thread per block. Pure FC needs just **one** right-hand
side irrespective of tensor rank. Several signed Fourier transforms are batched.
There is no singular-value cutoff, state-intensity cutoff or renormalization.

The positive bank norm provides TI omission bounds even when a CD spectrum
nearly cancels: `||W_j||_2 * missing_bank_norm`. This bound measures the requested
finite occupation space, not electronic-structure error. TD returns its signed
zero-time sum rules, a norm-scaled tail diagnostic and the allocated Gaussian
workspace. A small tail alone does not establish time-step/Nyquist convergence.
Operator forms and output arrays are resident memory in addition to the
reported chunk workspace.

## ECD and CPL

`harmonic_circular_spectrum` takes electric moments in `e a0` and magnetic
moments **already divided by c and expressed in the same electric units**.
For magnetic moments in `e hbar/m_e`, multiply by the fine-structure constant;
for Bohr magnetons multiply by half that constant. This avoids the common
factor-of-two/137 ambiguity. Input moments are in the order `<i|O|f>` for the
original lower-to-upper model; both are conjugated and transported for emission.

\[
 D=|\mu|^2,\quad M=|m/c|^2,\quad
 R=\operatorname{Im}[\mu\cdot(m/c)^*].
\]

The photon convention is propagation along `+z`,
`e_plus=(x+i*y)/sqrt(2)`. For `g=2(I_plus-I_minus)/(I_plus+I_minus)`,
`g_abs=4R/(D+M)` and `g_em=-4R/(D+M)` with **R in the oriented moment order**.
The conjugation on reversing the transition changes R's sign. The magnetic
norm is retained so that the exact transition ratio respects `|g|<=2`.
Ratios at unresolved intensities or TD points violating this bound have an
explicit false validity mask; spectra themselves are not clipped.

CPL outputs a strength representation; multiply its components by the positive
photon wavenumber cubed for a photon-rate spectrum. This factor cancels in g.
Absolute molar ECD/ellipticity and environmental/local-field corrections are
not inferred. Input electric and magnetic tensors must share phase, gauge,
Cartesian frame and origin. The vibronic engine cannot repair an inconsistent
electronic magnetic operator.

## Degenerate TPA and TPCD

`harmonic_two_photon_spectrum` accepts a complex symmetric electric tensor S
and its derivatives. Its linearly polarized isotropic normalization is

\[
 \langle|S_{ij}e_i e_j|^2\rangle
 =(|\operatorname{Tr}S|^2+2\|S\|^2)/15,
\]

matching `matrix_gfn2.TDATwoPhotonResult.isotropic_strength_au`.
`transition_tensor_au` and its existing directional/Cartesian derivatives can
therefore supply the electric response. Cartesian derivatives must first be
transported through SMITH into the declared ESALC chart. The circular value is
`(3||S||^2-|Tr S|^2)/15`.

TPCD additionally requires **both** mixed E1–M1 and E1–E2 tensors, including
explicit zeros if one contribution is known to vanish. The input convention is
defined by the complete absorption amplitude

\[
 A=S_{ij}e_i e_j+U_{ij}e_i(n\times e)_j
       +\frac{ik}{6}Q_{ijk}e_i e_j n_k.
\]

Here U includes division of magnetic moments by c; Q uses a traceless electric
quadrupole in indices j,k; `k=2 pi nu_photon` in inverse bohr. **Both mixed
tensors include all photon placements and time orderings**. Raw response
tensors containing only one placement are not this API's U/Q. Effective
absorption tensors use `<final|response|initial>` order, as fixed by this
amplitude (unlike the rotatory-strength convention above).

The calculation uses a normalized SO(3) quadrature exact for the rank-six
polynomials involved. TPCD is the plus-minus difference of the first-order
interference of S with U and Q; pure magnetic/quadrupole squares are excluded.
Electric and magnetic/quadrupole contributions can be inspected separately.
Only **degenerate, co-propagating** photons are currently implemented. Values
are response strengths, not GM cross sections. The photon frequency at which
the electronic tensors were calculated is explicit and fixed across a vibronic
band; resonant vibronic intermediate-state denominators are not recomputed here.

TPCD requests must specify `gauge: "length"`, `tensor_origin_bohr` and positive
`photon_wavenumber_cm`. This records a common convention; it **does not certify
origin independence** of approximate electronic tensors. Modified velocity
gauge response calculations require their own producer and tensor conversion,
not relabeling of length-gauge inputs.

## Weak-field MCD, including degenerate manifolds

`harmonic_mcd_spectrum` handles one resolved electronic Zeeman branch. Inputs
are absorption amplitudes `<final|mu|initial>`, derivatives `dmu_i/dB_j` per tesla,
transition-energy slopes in `cm^-1/T`, and lower-state slopes **relative to the
ensemble mean**. Electronic populations must be normalized over all branches.
The response is longitudinal (`B` parallel to photon propagation) and isotropic.

`harmonic_mcd_manifold_spectrum` handles full degenerate lower/upper electronic
subspaces without selecting arbitrary eigenvectors. Its dipole array is
`dipole[g,e,i]=<upper_e|mu_i|lower_g>`. Zeeman operators have shape `(3,n,n)`
and may be complex, off-diagonal and mutually noncommuting. If D has the usual
upper-by-lower matrix order, their energy/population contractions are

\[
 A\sim-\operatorname{Tr}(D^\dagger Z_u D-Z_lD^\dagger D),\qquad
 C\sim-\frac{hc}{k_B}\operatorname{Tr}[(Z_l-\langle Z\rangle)D^\dagger D].
\]

The B contribution uses the supplied electric field response and its HT
derivatives, excluding singular mixing inside these retained degenerate
subspaces. The implementation has no electronic small-gap denominator and is
invariant under arbitrary unitary changes of either electronic basis. Each
degenerate manifold must share one harmonic surface. Distinct surfaces are
separate transitions. Spin/SOC can be included in the supplied electronic
Hamiltonian/Zeeman operators; these are not reconstructed from an electric
transition dipole.

The explicit output convention is

\[
 \Delta I(\nu)/B=A L'(\nu-\nu_{if})+
              B_0 L(\nu-\nu_{if})+C_0 L(\nu-\nu_{if})/T.
\]

TI returns all three coefficient progressions. TD evaluates the A derivative
analytically by multiplying the correlation by `i*tau`, then returns the
combined MCD profile per tesla. It does not differentiate sampled spectra.
The paramagnetic C contribution requires T>0: the zero-temperature degenerate
limit is not an analytic weak-field response. Saturation at finite fields and
field derivatives of vibrational force fields are outside this approximation.
There is no claim of automatic electronic MCD response from a GDV output that
does not contain it.

## Adaptive TI and restart

All five optical front ends accept the shared controls:

```json
{
  "method": "TI",
  "selection": "adaptive",
  "target_fraction": 0.99,
  "maximum_states": 100000,
  "maximum_transitions": 100000,
  "maximum_integrals": 500000,
  "checkpoint_path": "optical.ti.npz"
}
```

Add `"resume": true` and increase the budgets to continue. A new calculation
must use a new checkpoint path. Omitting class/quanta limits in adaptive mode
uses all excitation classes and total initial/final quanta caps of 128; the
per-mode proposal cap is independently controlled (default 128). Explicitly
small caps may exhaust the proposal domain before reaching the target; that is
reported as unconverged rather than changing the Hamiltonian or renormalizing.

The stopping norm includes every operator channel and cannot be canceled by
positive/negative ECD, MCD or TPCD contributions. Outputs include
`captured_fraction`, `missing_bank_norm`, `observable_omission_bounds`,
`converged`, pending transitions, exhausted budgets and restart provenance.
The bounds apply to each signed stick sum and corresponding unbroadened
correlation, in the supplied operator units. They do not certify a relative
error in a dissymmetry ratio with a small denominator. Electronic response and
gauge/origin requirements described above remain in force.

See `SATI_TI_selection_design.md` for checkpoint compatibility, atomic writes,
periodic I/O controls and the precise signed omission certificate.

## Inputs, provenance and qualification

Schema: `docs/schemas/matrix.sati.optical_request.v1.json`.
Each property record contains `value`, optional `gradient_esalc` and optional
`reference_esalc`. Complex data use `{"real": [...], "imag": [...]}`. Unknown
root/property fields are rejected. Results include the configuration SHA256,
the native ESALC basis fingerprint, property conventions and numerical controls.

The bounded regression covers independent TI/TD complex cross correlations,
finite-temperature emission transport, TPA analytic invariants and GFN2
normalization, proper rotations, chirality reversal, separate M1/E2 interference,
MCD finite-field limits and unitary covariance of degenerate manifolds. These
are mathematical/software checks, not a published molecular ECD/MCD/TPCD
benchmark or evidence of outperforming FCclasses3.

### Primary references

- Cerezo and Santoro, FCclasses3, J. Comput. Chem. 44, 626–643 (2023),
  [doi:10.1002/jcc.27027](https://doi.org/10.1002/jcc.27027).
- Tinoco, Two-photon circular dichroism, J. Chem. Phys. 62, 1006 (1975),
  [doi:10.1063/1.430566](https://doi.org/10.1063/1.430566).
- Origin-independent two-photon circular dichroism calculations in coupled
  cluster theory, PCCP (2016),
  [doi:10.1039/C6CP01653G](https://doi.org/10.1039/C6CP01653G).
- Stephens, Theory of Magnetic Circular Dichroism, J. Chem. Phys. 52,
  3489–3516 (1970).
- Baiardi, Bloino and Barone, JCTC 9, 4097–4115 (2013),
  [doi:10.1021/ct400450k](https://doi.org/10.1021/ct400450k).
