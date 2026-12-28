# Native GDV multiconfiguration PBE energies

This change set adds state-resolved energy evaluation to a private GDV J.32+
installation. The energy path uses the native GDV CAS solver, its integrals and
quadrature. PySCF is an independent qualification reference, not a production
dependency. The installed executables used by existing calculations are preserved.

## Changes to the native links

**L510:** one call at the end of `Davids` collects the completed CI roots from
native archives. The added routines construct each state's spin-resolved 1-RDM
and alpha-beta 2-RDM, occupation descriptor and opposite-spin cumulant energy.
Native string order, fermionic signs, MO coefficients and transformed integrals
are reused. Cached one-body string actions avoid repeated index/sign generation
inside the four-index contraction. CASSCF optimization and the Davidson solver
are unchanged.

**L608:** `DFTSP` loads the individual states, forms their common descriptor,
and assembles the energies. `PDFTW2` integrates exchange and Stoll-separated
parallel/antiparallel correlation. The added routines use the existing Gaussian
PW91Lc/PBEH0 kernels. Both links use fixed-format source, Gaussian workspace
management, implicit double precision outside I–N, and names of at most six
characters for new variables. Key conventions are documented in English.

The existing CAS-PDFT classical term used `ScaHFX=-1`. It is corrected to zero
in this private build: the classical reference must contain Coulomb energy and
no exact exchange. Raw native `EPDFT` output retains Gaussian's PBE constants.
The separately labelled `MATRIX MC energies` controls and the new functional
use the standard PBE constants used by the existing PySCF implementation.
The beta conversion is an analytic gradient rescaling of the native PBEH0
kernel; no molecular data or energy errors enter it.

## Activation

Use a full-rank AO basis and a real singlet full-CAS reference with the native
Hartree–Waller/Davidson representation (`NoFullDiag`). The qualified electronic
path uses at least three active alpha and beta electrons, as required by the
existing native direct solver. For several states, specify positive normalized
state-average weights. The interface supplies energies; nuclear gradients,
Hessians and state couplings are not added by this change set.

In addition to the usual CAS route, use:

```text
%Subst L510 /local/scratch/home/enzo/gdv-mcpdft-20261225/build/
%Subst L608 /local/scratch/home/enzo/gdv-mcpdft-20261225/build/
...
ExtraLink=L608
IOp(3/74=10009,5/39=1,5/299=1,6/128=104,6/299=1)
```

The `%Subst` argument is a **directory**, not an executable filename.
`5/299=1` exports the completed states. `6/299=1` activates the new energy
path; these are private development options. `6/128=104` selects translated
CAS-PDFT, and `3/74=10009` selects PBE. Without the new options the existing
CAS-PDFT path is retained, including the classical-term correction above.
`6/298=1` additionally exports the native quadrature for independent checks;
it is not needed in production.

The coefficients are those of the adopted executable model:

```text
D   = sum_s w_s * (1/2) sum_sigma Tr[d_sigma - d_sigma^2]
chi = min(1, [D/(2/3)]^6)
a   = 1/5
b   = 1/(5 - 2*chi)

E_s = Eclass_s + a*(ECAS_s - Eclass_s) + (1-a)*Xt_s
    + (1-a*chi)*Css_t_s + (1-b*chi)*Cos_t_s + (b-a)*Kos_s
```

Every state uses the same `D`, `chi` and `b`. All energies and integrals are
in hartree. The exported 2-RDM uses
`Gamma_ab(p,q,r,s)=<a†_pα a_qα a†_rβ a_sβ>`.
Occupied inactive orbitals contribute explicitly to the full density and
the on-top pair density. Their MM or solvent interpretation is unchanged.

## Reproduction on Oracle

The validated native tree is `/home/enzo/gaussian_versions/gdv.j32/gdv`.
The isolated build is `/local/scratch/home/enzo/gdv-mcpdft-20261225/build`.
The build helper uses the native Gaussian preprocessing, archive and link rules
with NVIDIA/PGI 21.7, matching the installed build configuration. Run the scripts
on Oracle; electronic validation is not permitted on the laptop.

1. Copy this directory to the development root and run
   `prepare_isolated_build.py`. It stages private L510/L608 sources and archives,
   links the unchanged dependencies and records their original fingerprints.
2. Apply `patch_l510.py ROOT NATIVE_SOURCE` and
   `patch_l608.py ROOT NATIVE_SOURCE`.
3. Build the changed routines with `build_changed.csh`:

   ```text
   l510 davids mcmexp mcmrdm mcmkos mclst mcmdav
   l608 dftsp pdftw2 mcmnst mcrd mcmpao mcmpi mcmxc xmpbe mcmc
   ```

4. `prepare_qualification.py ROOT` writes an equilibrium-water test using
   identical explicit STO-3G parameters in both codes. Its three-state
   CAS(6,4) comparison uses fixed orbitals, so it tests the energy and density
   interface independently of orbital-optimization convergence. The inactive
   space contains two doubly occupied orbitals.
5. Run its input through `matrix-gdv`, convert `water.chk` with native
   `formchk`, and run `qualify_states.py FOLDER OWNER`. `OWNER` contains the
   unchanged `mc_pbe_gradients.py` and `pbe_family_bridge.py` reference modules.
   The comparison calls their energy-only branch.

The comparison retains the exact native quadrature through PySCF's reset and
explicitly maps the native determinant-string order. It checks density matrices,
active ERIs, CAS energy replay, common coefficients and all three energy models.
The `mcmxc_check.F` and `mcmrdm_check.F` programs independently test the PBE
components and density builder. `qualify_indole_rdms.py` reuses the archived
indole CAS(10,9) CI vectors without performing any new electronic calculation.

Only this change set and its evidence belong in the repository. The licensed
GDV source tree and binaries remain on the authorized compute host.

## Status of molecular embedding

Fixed external charges use the native `Charge` infrastructure. A numerical
QM/MM qualification is a separate required pilot before switching the ongoing
indole calculations. Polarizable embedding is not activated by these MC options.
The existing L717/SERS work provides Gaussian multipole kernels and an optical
transition-space response model; the molecular-water response parameters and
its static/non-equilibrium reference must be specified separately.

## Translated r2SCAN extension

`patch_tr2scan.py` extends the state-resolved energy path in a separate private
L608 build. It reuses Gaussian's existing r2SCAN kernel (IExCor=86072).
The MC kinetic-energy density is translated with the same spin factors as
the density and its gradient. No CASSCF density, orbital or CI coefficient
is optimized by this energy evaluation. The original PBE mode is retained.
The translated meta-GGA formulation follows
[Hennefarth et al., DOI:10.1021/acs.jctc.5c00899](https://doi.org/10.1021/acs.jctc.5c00899).

On Oracle, copy the new patch, preparation and qualification scripts, the
original `patch_l608.py`, `mcrd.F`, and `build_changed.csh` into
`/local/scratch/home/enzo/gdv-tr2scan-20261225/`. After the qualified PBE build
has been prepared, run:

```sh
python prepare_tr2scan_build.py
python patch_l608.py /local/scratch/home/enzo/gdv-tr2scan-20261225 /home/enzo/gaussian_versions/gdv.j32/gdv
python patch_tr2scan.py /local/scratch/home/enzo/gdv-tr2scan-20261225
tcsh build_changed.csh l608 dftsp pdftw1 pdftw2
```

The state-density exporter in L510 is unchanged. For translated r2SCAN use
the new private L608 directory, `IOp(3/74=86072,5/299=1,6/128=104,6/299=2)`
and the same native real-singlet CASSCF/state-average settings as in the
qualified PBE input. `6/298=1` additionally exports the translated meta-GGA
grid for verification; it is unnecessary for ordinary energy evaluation.
The private options are development interfaces, not distributed Gaussian
keywords. Fully translated meta-GGA functionals are not exposed.

Qualification uses three matched water singlet references with inactive
orbitals. Native Gaussian tau is twice the LibXC convention. On the exact
native grid, independent PySCF evaluation reproduces the translated-density
on-top energy within 1.44e-9 hartree. The retained native r2SCAN kernel differs
from LibXC by up to 4.10e-7 hartree in total energies; the qualification reports
this kernel difference separately rather than relaxing the 1e-7 translation
criterion. No native functional constants are changed. This is an energy-only
qualification, not a qualification of MC-PDFT gradients.

## Symbolic CI workspace correction (L510 and L1003)

`patch_ci_record_workspace.py` and `mcmnrc.F` repair the native symbolic-CI
workspaces used by FullDiag and its orbital/configuration response. The indole
CAS(10,9) symbolic file contains four records larger than the former fixed
10,000-element arrays; the largest has 10,198 entries. Those arrays can therefore
overwrite neighbouring workspaces and change both the CI matrix and densities.
The new routine reads the actual record headers, reserves the required number
of integer/real words and restores the symbolic stream to its first record.
Small records retain the original 10,000-element allocation.

The correction covers `RefSc`, `STGAM`, `DotDBS` and `DoTDGm` in L510, and
`DoTDxq`, `DoTDxu`, `HSECD` and `HSECDn` in L1003. It changes no functional,
active space, state weights, convergence threshold or electronic Hamiltonian.
It repairs the existing SA-CASSCF response; it does not differentiate the new
MC-DFT energy functional.

Prepare a **new private build** from the qualified energy build. The updated
`prepare_isolated_build.py` also stages writable private copies of L1003 source
and archive. It removes only private aliases to installed mutable targets;
installed sources, archives and binaries remain intact.

```sh
python patch_ci_record_workspace.py BASE_BUILD NEW_BUILD
MATRIX_GDV_BUILD=NEW_BUILD tcsh build_changed.csh l510 dotdbs dotdgm refsc stgam mcmnrc
MATRIX_GDV_BUILD=NEW_BUILD tcsh build_changed.csh l1003 dotdxq dotdxu hsecd hsecdn mcmnrc
```

`BASE_BUILD` must contain the existing L510 changes and native L1003 source
and archive. The preparation copies mutable link archives, shares unchanged
read-only dependencies and creates separate compilation directories. It never
reuses an executable through a writable alias. L608 needs no change for this
correction and can remain selected from its existing qualified build.

Activate the corrected native response with:

```text
%Subst L510 NEW_BUILD/
%Subst L1003 NEW_BUILD/
```

No new private IOp is required. The source retains fixed format, implicit
integer names beginning I--N, implicit double precision elsewhere, variable
names of at most six characters and English comments.

Qualification on Oracle restores the three indole FullDiag energies to the
Davidson reference within 2.69e-8 hartree at the precision of the native printed
energies. An independent expectation/residual check of the saved Davidson CI
states gives residual norms below 3.7e-9 hartree. The standalone bounds-checked
Fortran test exercises records of 0, 99 and 10,198 entries and verifies that the
read position is restored. Python tests additionally check every affected
routine and isolation of source archives. Evidence is stored in
`docs/research/mr_pbe/indole_mc_nac_20261225/ci_record_workspace_20261226/`.
