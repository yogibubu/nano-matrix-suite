"""Physical spin-channel diagnostics and published PBE hybrid controls.

No fitted coefficients or new density functional. Reuse completed CASSCF
states, replay tPBE0, then evaluate the published lambda-MCPDFT expression.
Physical same/opposite-spin cumulants are not identified with AC correlation
energies or with the auxiliary translated spin densities of MC-PDFT.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pyscf
from pyscf import ao2mo, dft, fci, gto, lib, mcpdft, scf
from pyscf.gto.basis import parse_gaussian
from pyscf.mcpdft import _dms, otfnal

EV = 27.211386245981


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spin_cumulants(ci, norb, nelec):
    dm1s, dm2s = fci.direct_spin1.make_rdm12s(ci, norb, nelec)
    da, db = dm1s
    aa, ab, bb = dm2s
    same = []
    for pair, dm in [(aa, da), (bb, db)]:
        same.append(pair-np.einsum('pq,rs->pqrs', dm, dm)
                    +np.einsum('ps,rq->pqrs', dm, dm))
    opposite = ab-np.einsum('pq,rs->pqrs', da, db)
    dm1, dm2 = fci.direct_spin1.make_rdm12(ci, norb, nelec)
    np.testing.assert_allclose(dm1, da+db, rtol=0, atol=1e-10)
    np.testing.assert_allclose(dm2, aa+ab+ab.transpose(2, 3, 0, 1)+bb,
                               rtol=0, atol=1e-10)
    total = same[0]+same[1]+opposite+opposite.transpose(2, 3, 0, 1)
    np.testing.assert_allclose(total, _dms.dm2_cumulant(dm2, dm1s),
                               rtol=0, atol=1e-10)
    na, nb = nelec
    for pair, number in [(aa, na*(na-1)), (ab, na*nb), (bb, nb*(nb-1))]:
        np.testing.assert_allclose(np.einsum('pprr->', pair), number,
                                   rtol=0, atol=1e-9)
    if na <= 1:
        np.testing.assert_allclose(aa, 0, rtol=0, atol=1e-12)
    if nb <= 1:
        np.testing.assert_allclose(bb, 0, rtol=0, atol=1e-12)
    return np.asarray(same), opposite, total


def fixtures():
    ci = np.diag(np.sqrt([.7, .3]))
    ss, os, _ = spin_cumulants(ci, 2, (1, 1))
    # One electron of each spin: physical parallel pair density is zero.
    # Its cumulant need NOT be zero: it cancels disconnected terms made from
    # a fractional correlated 1-RDM. This is not physical parallel correlation.
    _, pairs = fci.direct_spin1.make_rdm12s(ci, 2, (1, 1))
    np.testing.assert_allclose(pairs[0], 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(pairs[2], 0, rtol=0, atol=1e-12)
    assert np.linalg.norm(ss) > .1
    assert np.linalg.norm(os) > .1
    triplet = np.zeros((6, 1))
    triplet[0, 0], triplet[-1, 0] = np.sqrt(.6), np.sqrt(.4)
    ss_t, os_t, _ = spin_cumulants(triplet, 4, (2, 0))
    np.testing.assert_allclose(os_t, 0, rtol=0, atol=1e-12)
    assert np.linalg.norm(ss_t) > .1
    values = []
    # Diagnostic Stoll split of parent PBE for a normalized hydrogenic orbital.
    # This is an approximate partition, not the physical two-electron split.
    for points in [200, 400]:
        x, weights = np.polynomial.legendre.leggauss(points)
        radius, radial_weights = 15*(x+1), 15*weights
        density = np.exp(-2*radius)/np.pi
        rho = np.array([density, -2*density, np.zeros(points), np.zeros(points)])
        empty = np.zeros_like(rho)
        exc_full = dft.libxc.eval_xc('GGA_C_PBE', (rho, rho), spin=1, deriv=0)[0]
        exc_spin = dft.libxc.eval_xc('GGA_C_PBE', (rho, empty), spin=1, deriv=0)[0]
        measure = 4*np.pi*radius**2*radial_weights
        total = float(measure@(2*density*exc_full))
        stoll_same = float(2*(measure@(density*exc_spin)))
        values.append(dict(radial_points=points, PBE_total_hartree=total,
                           Stoll_parallel_hartree=stoll_same,
                           Stoll_antiparallel_hartree=total-stoll_same))
    np.testing.assert_allclose(list(values[0].values())[1:], list(values[1].values())[1:],
                               rtol=0, atol=1e-9)
    assert abs(values[-1]['Stoll_parallel_hartree']) > 1e-6
    return dict(two_electron_parallel_pair_norm=float(np.linalg.norm(pairs[0])+np.linalg.norm(pairs[2])),
                two_electron_parallel_cumulant_norm=float(np.linalg.norm(ss)),
                polarized_opposite_cumulant_norm=float(np.linalg.norm(os_t)),
                parent_PBE_Stoll_partition=values,
                conclusion='Both a spin-resolved cumulant interaction and a Stoll PBE term must be distinguished from physical AC spin correlation. The two-electron singlet has zero parallel pair density, yet its parallel cumulant and Stoll PBE parallel term are nonzero.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('profile', choices=['mayccpvtz', 'junccpvtz'])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    assert platform.system() == 'Darwin'
    assert subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip() == 'Mac15,14'
    lib.num_threads(8)
    reference = args.root/'mc25_basis_active'/args.profile
    old_dir = args.root/('pbe_correlation_scaling_jun' if args.profile == 'junccpvtz'
                         else 'pbe_correlation_scaling')
    old = json.loads((old_dir/'result.json').read_text())
    req = old['request']
    wavefile = reference/'wavefunction.npz'
    assert sha(wavefile) == req['reference_wavefunction_sha256']
    assert req['ncas'] == 9 and req['nelecas'] == 10
    assert req['basis'] in ['may-cc-pVTZ', 'jun-cc-pVTZ']
    assert req['assigned_roots'] == dict(Lb=1, La=2)
    assert min(np.diag(req['transition_density_similarity_matrix'])) > .9
    args.output.mkdir(parents=True, exist_ok=True)
    request = dict(profile=args.profile, reference_sha256=sha(wavefile),
                   previous_result_sha256=sha(old_dir/'result.json'),
                   driver_sha256=sha(Path(__file__)), exchange_fraction=.25,
                   parameter_selection='none; published expressions and spin diagnostics only',
                   new_functional=False, basis=req['basis'], ncas=9, nelecas=10,
                   weights=[1/3]*3, grids_level=4, pyscf_version=pyscf.__version__)
    if (args.output/'request.json').exists():
        assert json.loads((args.output/'request.json').read_text()) == request
    else:
        (args.output/'request.json').write_text(json.dumps(request, indent=2))
    if (args.output/'result.json').exists():
        print('Completed result retained', flush=True)
        return
    fixture_results = fixtures()
    basisfile = args.root/'basis'/(req['basis'].lower()+'.gbs')
    basis = {e: parse_gaussian.load(str(basisfile), e) for e in ['C', 'N', 'H']}
    geometry = args.root/'indole_published.xyz'
    assert sha(basisfile) == req['basis_sha256']
    assert sha(geometry) == req['geometry_sha256']
    mol = gto.M(atom='\n'.join(geometry.read_text().splitlines()[2:]), unit='Angstrom',
                basis=basis, charge=0, spin=0, max_memory=64000, verbose=4,
                output=str(args.output/'native.log'))
    mf = scf.RHF(mol)
    mf.__dict__.update(lib.chkfile.load(str(reference/'rhf.chk'), 'scf'))
    mf.converged = True
    data = np.load(wavefile)
    standard = next(row for row in old['rows'] if row['coefficient'] == .75)
    native_rows = []
    for hybrid_type in ['average', 'lambda']:
        functional = 't'+otfnal.make_hybrid_fnal('PBE', .25, hyb_type=hybrid_type)
        model = mcpdft.CASSCF(mf, functional, 9, 10, grids_level=4).state_average_([1/3]*3)
        model.mo_coeff, model.mo_energy = data['mo_coeff'].copy(), data['mo_energy'].copy()
        model.ci = list(data['ci'].copy())
        model.e_mcscf, model.e_cas = data['energies'].copy(), data['e_cas'].copy()
        model.fcisolver.e_states = data['energies'].copy()
        model.converged = True
        model.compute_pdft_energy_(dump_chk=False)
        coefficient = .75 if hybrid_type == 'average' else 1-.25**2
        expected = np.asarray(standard['energies_hartree'])+(coefficient-.75)*np.asarray(
            old['implied_state_on_top_correlation_hartree'])
        err = float(np.max(abs(np.asarray(model.e_states)-expected)))
        np.testing.assert_allclose(model.e_states, expected, rtol=0, atol=1e-8)
        np.testing.assert_array_equal(model.mo_coeff, data['mo_coeff'])
        np.testing.assert_array_equal(np.asarray(model.ci), data['ci'])
        gaps = (np.asarray(model.e_states)-model.e_states[0])*EV
        native_rows.append(dict(hybrid_type=hybrid_type, functional=functional,
                                on_top_correlation_coefficient=coefficient,
                                energies_hartree=list(model.e_states), Lb_ev=float(gaps[1]),
                                La_ev=float(gaps[2]), gap_ev=float(gaps[2]-gaps[1]),
                                component_recombination_error_hartree=err))
        print(json.dumps(native_rows[-1]), flush=True)
    eri = ao2mo.restore(1, model.get_h2eff(model.mo_coeff), 9)
    spin_rows = []
    for name, ci in zip(['S0', 'Lb', 'La'], data['ci']):
        same, opposite, total = spin_cumulants(ci, 9, (5, 5))
        css = .5*float(np.einsum('pqrs,pqrs->', eri, same.sum(axis=0)))
        cos = float(np.einsum('pqrs,pqrs->', eri, opposite))
        combined = .5*float(np.einsum('pqrs,pqrs->', eri, total))
        np.testing.assert_allclose(css+cos, combined, rtol=0, atol=1e-9)
        spin_rows.append(dict(state=name, same_spin_cumulant_interaction_hartree=css,
                              opposite_spin_cumulant_interaction_hartree=cos,
                              total_cumulant_interaction_hartree=combined))
    assert sha(wavefile) == request['reference_sha256']
    result = dict(request=request, host=platform.node(), fixtures=fixture_results,
                  published_hybrid_controls=native_rows, spin_interaction_diagnostics=spin_rows,
                  limitation='Frozen full-interaction CASSCF states, state-specific energies. These are not a new active-space-dependent PBE functional, AC-integrated spin correlation energies, CMS/L-PDFT results, or a molecular validation of a new method.')
    (args.output/'result.json').write_text(json.dumps(result, indent=2))
    print('SPIN AND PUBLISHED-PBE CONTROLS COMPLETE', flush=True)


if __name__ == '__main__':
    main()
