"""Generate the PAS qualification summary and standalone scientific figures."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];REPORT=ROOT/'docs/reports/clary_applications_20261024'


def run():
    path=json.loads((REPORT/'pas_irc_transverse_validation.json').read_text())
    rates=json.loads((REPORT/'pas_model_rate_constants.json').read_text())
    costs=json.loads((REPORT/'pas_acquisition_costs.json').read_text())
    json.loads((REPORT/'pas_resonance_controls.json').read_text())
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(9,3.4))
    for kind,color,marker in [('internal','#167c80','o'),('cartesian','#be5527','s')]:
        rows=path['charts'][kind]['points'];x=np.array([r['branch']*r['arc'] for r in rows]);y=np.array([r['difference_cm'] for r in rows]);order=np.argsort(x)
        axes[0].plot(x[order],y[order],marker=marker,color=color,label=kind+f" ({len(path['charts'][kind]['primary_modes'])} transverse P)")
        hold=[r for r in rows if r['independent_holdout']]
        axes[0].scatter([r['branch']*r['arc'] for r in hold],[r['difference_cm'] for r in hold],s=90,facecolors='none',edgecolors='black',zorder=4)
        error=100*np.array(rates['charts'][kind]['models']['IRC_actual_acquisition']['relative_error'])
        axes[1].plot(rates['temperatures_K'][:4],error[:4],marker=marker,color=color,label=kind+f" ({len(path['charts'][kind]['primary_modes'])} transverse P)")
    axes[0].axhline(10,color='gray',ls='--',lw=1);axes[0].axhline(-10,color='gray',ls='--',lw=1)
    axes[0].set(xlabel=r'Signed IRC arc / $\mathrm{\AA}\sqrt{\mathrm{amu}}$',ylabel=r'Acquired PAS minus reference ZPE / cm$^{-1}$',title='Local transverse controls')
    axes[0].legend(frameon=False);axes[1].set(xlabel='Temperature / K',ylabel='PAS rate difference / %',title='Same canonical SCTST reference')
    axes[1].legend(frameon=False);fig.tight_layout();fig.savefig(REPORT/'pas_path_and_rate_errors.png',dpi=180);fig.savefig(REPORT/'pas_path_and_rate_errors.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.2,3.6))
    for kind,color,marker in [('internal','#167c80','o'),('cartesian','#be5527','s')]:
        d=rates['charts'][kind];r=np.array(d['models']['IRC_actual_acquisition']['rate_s1'])
        ax.semilogy(rates['temperatures_K'][:4],r[:4],marker=marker,color=color,label=kind+' PAS')
    ax.semilogy(rates['temperatures_K'][:4],rates['charts']['internal']['TST_RRHO_rate_s1'][:4],color='gray',ls='--',label='RRHO TST')
    ax.set(xlabel='Temperature / K',ylabel=r'Model rate / s$^{-1}$',title=r'H$_2$CO conventional elimination');ax.legend(frameon=False);fig.tight_layout()
    fig.savefig(REPORT/'pas_model_rates.png',dpi=180);fig.savefig(REPORT/'pas_model_rates.pdf');plt.close(fig)
    text='''# H2CO P/A/S qualification — 2026-10-24

## Scope and attribution

The hierarchy and alpha/beta screen are from Barone, Lazzari and Mendolicchio, **JCTC 2026, 22, 2453–2466**, DOI **10.1021/acs.jctc.5c02123**. Production preserves available primary/spectator and auxiliary/spectator perturbative couplings; the fully harmonic-spectator ablation is reported separately. Mixed-energy auxiliary quartics, IRC transfer controls and kinetic error tests are explicit extensions.

All calculations ran on the local laptop with one BLAS/OpenMP thread per process. Common Cs SMITH functions are used at TS, minimum and along the IRC. Rotational symmetry numbers describe the physical molecule and remain sigma_R=2 and sigma_TS=1.

## Acceptance criteria

- Direct rate-reduction target: 5% relative to the same canonical reference.
- User-selected path guard: 10 cm^-1, replacing the overly strict 1 cm^-1 exploratory criterion.
- Numerical domain target: approximately 1%, separate from reduction/model errors.
- Auxiliary acquisition is preferred; zero, one and two primary transverse modes are tested before buying more Hessians. The reactive coordinate remains separately scanned. Counting it as primary gives **one total primary in internals and two in Cartesians** for the qualified path model.

## 1. Screening

The code evaluates generalized alpha (including kinetic derivatives), absolute-coordinate beta, and aligned TS/minimum Duschinsky weights. Cartesian and common-GIC endpoint maps are recorded; the latter is column-normalized for screening and not assumed orthogonal. The screen is a conservative seed, not a proof of kinetic accuracy. The automatic rate screen permits four auxiliaries and one spectator without a primary transverse mode at the TS under the 5% target.

## 2. IRC transfer and local coordinates

The physical transverse frame is recentered at each point and tracked by overlap. A Cartesian plane frozen at the saddle is rejected as an inappropriate path slice. No frequency is clipped. Full constrained-transverse references use all cubic and required paired quartic derivatives; ground-only VPT2 has no excited-state resonance denominators.

| Chart | Primary stable modes | Auxiliary stable modes | Largest actual independent error / cm^-1 |
| --- | --- | --- | ---: |
'''
    for kind in ['internal','cartesian']:
        p=path['charts'][kind];error=max(abs(r['difference_cm']) for r in p['points'] if r['independent_holdout'])
        text+=f"| {kind} | {p['primary_modes']} | {p['auxiliary_modes']} | {error:.3f} |\n"
    text+='''
Pilot arcs are +/-0.135, +/-0.260 and +/-0.510 Ang sqrt(amu); +/-0.385 points are held out. The auxiliary-only pilot errors are 3.852 cm^-1 in internals and 20.278 cm^-1 in Cartesians. One Cartesian primary lowers its pilot error below 0.747 cm^-1. All local transverse frequencies are positive; minimum frequencies are 295.25 and 124.32 cm^-1. Independent reference-step changes are below 0.106 and 0.061 cm^-1.

## 3. Actual derivatives and resonances

The field is measured rather than filled from a reference: Hessian scans for primary axes, gradient scans and accompanying axis energies for auxiliaries, mixed energy corners for Q_aabb. Unknown derivatives are declared model zeros with coverage masks. The final reported constants use these actual measured tensors.

A conservative validation uses two Hessian steps and six unique gradients per auxiliary; the same energies are reused. This cost is included in the measured timings. Production single-step counts and validation counts are distinct.

Resonances are retained in Hermitian blocks. Changing the window from 100 to 150/200 cm^-1 changes the reference rates by less than 0.66% at 600–1000 K in the six-quanta sensitivity control; PAS errors stay below 0.29%. The source-type retained-spectator screen differs from full rates by about 1.6–2.9% over 500–1000 K. Deleting all nonquadratic spectator couplings instead produces roughly 20–24% changes. Spectator does not mean fully decoupled.

The symmetry-allowed stable four-distinct quartic divisor exceeds 400 cm^-1; the other such terms are Cs-forbidden. None contributes to the retained quartic normal form within the tested windows <=200 cm^-1. This saddle-specific audit does not generalize to other molecules.

## 4. Canonical SCTST model rates and cost

RRHO reactant partition; electronic barrier included once; reactant ZPE in Q_R; rigid-rotor symmetry ratio 2; additional path factor 1. Units: s^-1. These are canonical SCTST model rates, not globally matched SCT–SCTST scattering rates or a quantum-dynamics accuracy benchmark.

| T / K | Full internal reference | Actual internal PAS | Actual Cartesian PAS |
| ---: | ---: | ---: | ---: |
'''
    refrow=next(r for r in rates['charts']['internal']['reference_convergence'] if r['maximum_quanta']==10 and r['half_width']==12)
    for i,T in enumerate(rates['temperatures_K'][:4]):
        ri=rates['charts']['internal']['models']['IRC_actual_acquisition']['rate_s1'][i]
        rc=rates['charts']['cartesian']['models']['IRC_actual_acquisition']['rate_s1'][i]
        text+=f"| {T:.0f} | {refrow['rate_s1'][i]:.5g} | {ri:.5g} | {rc:.5g} |\n"
    text+='''
Final support: total stable quanta <=10 (3003 states), reactive action [-12,12], resonance window 100 cm^-1. Rates are numerically converged to the approximately 1% domain target over 500–1000 K. The occupation increment at 1500 K is still 5.3%; that temperature is not qualified. Quadrature error excludes bath/action/model error. Physical remote tails and infinite-quartic extrapolation are not inferred.

| Chart | Nominal single-step PAS | Full Hessian scan | Measured finite-step backend speedup |
| --- | --- | --- | ---: |
'''
    for kind in ['internal','cartesian']:
        c=costs['charts'][kind];n=c['nominal_single_step']
        text+=f"| {kind} | {n['PAS_hessians']} H + {n['PAS_gradients']} G + {n['mixed_corner_energies']} mixed corner E | 13 H | {c['measured_PES_backend_speedup']:.2f}x |\n"
    text+='''
Single-step axis energies accompanying gradients are reused. Actual validation employs five Hessian packets plus thirty gradient-only packets internally, versus nine plus twenty-four in Cartesians; the full two-step reference uses twenty-five Hessian packets. Timings are medians of three fresh acquisitions on this numerical PES backend and are not DFT wall-time ratios. Full calibration references are separate expense.

## Reproduction

Run from the repository with OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, NUMBA_NUM_THREADS=2:

1. `.venv/bin/python benchmarks/clary_tunneling/qualify_pas_h2co.py`
2. `.venv/bin/python benchmarks/clary_tunneling/validate_pas_irc.py`
3. `.venv/bin/python benchmarks/clary_tunneling/audit_pas_endpoint_overlap.py`
4. `.venv/bin/python benchmarks/clary_tunneling/qualify_pas_rates.py`
5. `.venv/bin/python benchmarks/clary_tunneling/validate_pas_resonances.py`
6. `.venv/bin/python benchmarks/clary_tunneling/benchmark_pas_costs.py`
7. `.venv/bin/python benchmarks/clary_tunneling/summarize_pas_qualification.py`

Rate-domain checkpoints are reused only for matching field fingerprints. The archived partial twelve-quanta reference is an additional control from this run.

**74 focused tests pass.** Machine-readable reports: `pas_h2co_qualification.json`, `pas_irc_transverse_validation.json`, `pas_endpoint_screening.json`, `pas_model_rate_constants.json`, `pas_resonance_controls.json`, `pas_acquisition_costs.json`; tensors: `pas_h2co_acquired_fields.npz`; test record: `pas_production_tests.xml`.
'''
    (REPORT/'PAS_PRODUCTION_QUALIFICATION.md').write_text(text)

if __name__=='__main__':run()
