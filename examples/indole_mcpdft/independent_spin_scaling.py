"""User-requested exploratory spin scaling and SOS controls on frozen indole.

Fixed 25% exchange and identical CAS states. The PBE spin partition is the
Stoll convention applied to translated densities, not physical AC channels.
Whole-channel, CAS-only and complementary-hybrid scans are kept distinct.
No fit, model selection, orbital optimization or new-functional claim.
"""
import argparse
import csv
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pyscf
from pyscf import dft, gto, lib, mcpdft, scf
from pyscf.gto.basis import parse_gaussian
from pyscf.mcpdft import _dms, otfnal
from pyscf.mcpdft.otpd import get_ontop_pair_density

from spin_channels_and_published_pbe import EV, sha

FACTORS = (0., .5, 1., 1.5)
HYBRID_WEIGHTS = (0., .25, .5, .75)


def point(energy, **metadata):
    energy = np.asarray(energy)
    gaps = (energy-energy[0])*EV
    return dict(**metadata, energies_hartree=energy.tolist(), Lb_ev=float(gaps[1]),
                La_ev=float(gaps[2]), gap_ev=float(gaps[2]-gaps[1]),
                centroid_ev=float((gaps[1]+gaps[2])/2),
                order='Lb<La' if gaps[1] < gaps[2] else 'La<Lb')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    assert platform.system() == 'Darwin'
    assert subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip() == 'Mac15,14'
    lib.num_threads(8)
    prior_file = args.root/'spin_pbe_controls_jun/result.json'
    prior = json.loads(prior_file.read_text())
    old = json.loads((args.root/'pbe_correlation_scaling_jun/result.json').read_text())
    reference = args.root/'mc25_basis_active/junccpvtz'
    wavefile = reference/'wavefunction.npz'
    assert sha(wavefile) == prior['request']['reference_sha256']
    assert prior['request']['basis'] == 'jun-cc-pVTZ'
    assert old['request']['assigned_roots'] == dict(Lb=1, La=2)
    request = dict(driver_sha256=sha(Path(__file__)), helper_sha256=sha(Path(__file__).with_name('spin_channels_and_published_pbe.py')),
                   prior_result_sha256=sha(prior_file), reference_sha256=sha(wavefile),
                   exchange_fraction=.25, grid_level=4, basis='jun-cc-pVTZ',
                   ncas=9, nelecas=10, weights=[1/3]*3, factors=list(FACTORS),
                   complementary_hybrid_weights=list(HYBRID_WEIGHTS),
                   spin_partition='CAS spin-block cumulant interactions; Stoll split of parent PBE or LYP evaluated on translated spin densities',
                   parameter_selection='none; a priori exploratory grid, not a fit',
                   pyscf_version=pyscf.__version__, orbital_optimization=False)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'request.json').exists():
        assert json.loads((args.output/'request.json').read_text()) == request
    else:
        (args.output/'request.json').write_text(json.dumps(request, indent=2))
    if (args.output/'result.json').exists():
        print('Completed result retained', flush=True)
        return
    data = np.load(wavefile)
    basisfile = args.root/'basis/jun-cc-pvtz.gbs'
    geometry = args.root/'indole_published.xyz'
    assert sha(basisfile) == old['request']['basis_sha256']
    assert sha(geometry) == old['request']['geometry_sha256']
    mol = gto.M(atom='\n'.join(geometry.read_text().splitlines()[2:]), unit='Angstrom',
                basis={e: parse_gaussian.load(str(basisfile), e) for e in ['C','N','H']},
                charge=0, spin=0, max_memory=64000, verbose=4, output=str(args.output/'native.log'))
    mf = scf.RHF(mol)
    mf.__dict__.update(lib.chkfile.load(str(reference/'rhf.chk'), 'scf'))
    mf.converged = True

    def prepared(functional):
        model = mcpdft.CASSCF(mf, functional, 9, 10, grids_level=4).state_average_([1/3]*3)
        model.mo_coeff, model.mo_energy = data['mo_coeff'].copy(), data['mo_energy'].copy()
        model.ci = list(data['ci'].copy())
        model.e_mcscf, model.e_cas = data['energies'].copy(), data['e_cas'].copy()
        model.fcisolver.e_states = data['energies'].copy()
        model.converged = True
        return model

    model = prepared('tPBE')
    ot = model.otfnal
    ot.grids.build(with_non0tab=True)
    native_pbe = np.asarray(prior['published_hybrid_controls'][0]['energies_hartree'])
    cas_ss = np.array([s['same_spin_cumulant_interaction_hartree'] for s in prior['spin_interaction_diagnostics']])
    cas_os = np.array([s['opposite_spin_cumulant_interaction_hartree'] for s in prior['spin_interaction_diagnostics']])
    channel_rows = []
    for state, ci in enumerate(data['ci']):
        checkpoint = args.output/f'grid_state_{state}.json'
        if checkpoint.exists():
            channel_rows.append(json.loads(checkpoint.read_text()))
            continue
        dm1s = model.make_one_casdm1s(model.ci, state=state)
        dm2 = model.make_one_casdm2(model.ci, state=state)
        cumulant = _dms.dm2_cumulant(dm2, dm1s)
        full_dm1s = _dms.casdm1s_to_dm1s(ot, dm1s, mo_coeff=model.mo_coeff,
                                       ncore=model.ncore, ncas=9)
        ni = ot._numint
        evaluators = [ni._gen_rho_evaluator(mol, dm, hermi=1, with_lapl=False) for dm in full_dm1s]
        totals = dict(PBE_total=0., PBE_parallel=0., LYP_total=0., LYP_parallel=0.)
        active = model.mo_coeff[:,model.ncore:model.ncore+9]
        for ao, mask, weights, coords in ni.block_loop(mol, ot.grids, mol.nao_nr(), 1, 2000):
            rho = np.asarray([m[0](0, ao, mask, 'GGA') for m in evaluators])
            pi = get_ontop_pair_density(ot, rho, ao, cumulant, active, 0, mask)
            translated = ot.get_rho_translated(pi, rho)
            total_density = translated[:,0].sum(axis=0)
            empty = np.zeros_like(translated[0])
            for name in ['PBE','LYP']:
                code = 'GGA_C_'+name
                exc = dft.libxc.eval_xc(code, translated, spin=1, deriv=0)[0]
                ss = (translated[0,0]*dft.libxc.eval_xc(code, (translated[0], empty), spin=1, deriv=0)[0]
                      +translated[1,0]*dft.libxc.eval_xc(code, (empty, translated[1]), spin=1, deriv=0)[0])
                totals[name+'_total'] += float(weights@(total_density*exc))
                totals[name+'_parallel'] += float(weights@ss)
        for name in ['PBE','LYP']:
            totals[name+'_antiparallel'] = totals[name+'_total']-totals[name+'_parallel']
        np.testing.assert_allclose(totals['PBE_total'], old['implied_state_on_top_correlation_hartree'][state], rtol=0, atol=1e-8)
        np.testing.assert_allclose(totals['LYP_parallel'], 0, rtol=0, atol=1e-10)
        checkpoint.write_text(json.dumps(totals, indent=2))
        channel_rows.append(totals)
        print('Completed independent grid decomposition state', state, flush=True)

    lyp = prepared('t'+otfnal.make_scaled_fnal('GGA_X_PBE,GGA_C_LYP', hyb_x=.25,
                                              hyb_c=.25, fnal_x=.75, fnal_c=.75))
    lyp.compute_pdft_energy_(dump_chk=False)
    pbe_c = np.array([r['PBE_total'] for r in channel_rows])
    lyp_c = np.array([r['LYP_total'] for r in channel_rows])
    expected_lyp = native_pbe+.75*(lyp_c-pbe_c)
    np.testing.assert_allclose(lyp.e_states, expected_lyp, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(lyp.mo_coeff, data['mo_coeff'])
    np.testing.assert_array_equal(np.asarray(lyp.ci), data['ci'])
    rows = []
    for correlation, baseline in [('PBE', native_pbe), ('LYP', np.asarray(lyp.e_states))]:
        ot_ss = np.array([r[correlation+'_parallel'] for r in channel_rows])
        ot_os = np.array([r[correlation+'_antiparallel'] for r in channel_rows])
        whole_ss, whole_os = .25*cas_ss+.75*ot_ss, .25*cas_os+.75*ot_os
        for ss in FACTORS:
            for os in FACTORS:
                rows.append(point(baseline+(ss-1)*whole_ss+(os-1)*whole_os,
                                  family='whole_correlation_channels', correlation=correlation,
                                  parallel_factor=ss, antiparallel_factor=os))
                rows.append(point(baseline+.25*(ss-1)*cas_ss+.25*(os-1)*cas_os,
                                  family='CAS_cumulant_only', correlation=correlation,
                                  parallel_factor=ss, antiparallel_factor=os))
        for ss in HYBRID_WEIGHTS:
            for os in HYBRID_WEIGHTS:
                rows.append(point(baseline+(ss-.25)*(cas_ss-ot_ss)+(os-.25)*(cas_os-ot_os),
                                  family='complementary_hybrid_weights', correlation=correlation,
                                  parallel_factor=ss, antiparallel_factor=os))
    assert sha(wavefile) == request['reference_sha256']
    result = dict(request=request, host=platform.node(), on_top_channels=channel_rows,
                  LYP_native_recombination_error_hartree=float(np.max(abs(np.asarray(lyp.e_states)-expected_lyp))),
                  rows=rows,
                  scope='Frozen state-specific exploratory energy definitions. Same reference, geometry, basis, PBE exchange and 25% wavefunction exchange. Factors are not fitted or adopted.',
                  limitation='Stoll/translated and cumulant channel conventions are not physical spin-resolved AC correlation energies. SOS labels apply only to deleting a complete channel of this stated model. No gradients, CMS/L-PDFT Hamiltonians, spin-multiplet accuracy or new nonempirical functional are qualified.')
    (args.output/'result.json').write_text(json.dumps(result, indent=2))
    columns = ['family','correlation','parallel_factor','antiparallel_factor','Lb_ev','La_ev','gap_ev','centroid_ev','order']
    with (args.output/'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    for row in rows:
        if row['family']=='whole_correlation_channels' and (row['parallel_factor'],row['antiparallel_factor']) in [(1.,1.),(0.,1.),(1.,0.)]:
            print(json.dumps({k:row[k] for k in columns}), flush=True)
    print('INDEPENDENT SPIN SCALING COMPLETE', flush=True)


if __name__ == '__main__':
    main()
