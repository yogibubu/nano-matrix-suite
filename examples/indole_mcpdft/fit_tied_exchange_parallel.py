"""Fit exchange = CAS parallel weight, with independent antiparallel weight.

Reuses frozen indole CASSCF states and the verified spin-channel convention.
Checks old 25% calibration, old average-hybrid slope and new native average
hybrids before applying the explicit antiparallel correction. Empirical pilot.
"""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pyscf
from pyscf import gto, lib, mcpdft, scf
from pyscf.gto.basis import parse_gaussian
from pyscf.mcpdft import otfnal

from fit_indole_spin_weights import EV, sha, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    assert platform.system() == 'Darwin'
    assert subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip() == 'Mac15,14'
    lib.num_threads(8)
    scan_file = args.root/'independent_spin_scaling_jun/result.json'
    spin_file = args.root/'spin_pbe_controls_jun/result.json'
    target_file = args.root/'indole_calibration_targets.json'
    old_fit_file = args.root/'indole_spin_calibration.json'
    fraction30_file = args.root/'pbe_fraction30_recombined.json'
    reference = args.root/'mc25_basis_active/junccpvtz'
    wavefile = reference/'wavefunction.npz'
    scan = json.loads(scan_file.read_text())
    spin = json.loads(spin_file.read_text())
    target_record = json.loads(target_file.read_text())
    old_fit = json.loads(old_fit_file.read_text())
    assert old_fit['scan_sha256'] == sha(scan_file)
    assert old_fit['target_sha256'] == sha(target_file)
    assert sha(wavefile) == scan['request']['reference_sha256']
    assert scan['request']['exchange_fraction'] == .25
    target = np.array([target_record['Lb_ev'], target_record['La_ev']])
    data = np.load(wavefile)
    channels = scan['on_top_channels']
    kss = np.array([r['same_spin_cumulant_interaction_hartree'] for r in spin['spin_interaction_diagnostics']])
    kos = np.array([r['opposite_spin_cumulant_interaction_hartree'] for r in spin['spin_interaction_diagnostics']])

    def baseline(correlation):
        return np.asarray(next(r['energies_hartree'] for r in scan['rows']
                               if r['family']=='complementary_hybrid_weights'
                               and r['correlation']==correlation
                               and r['parallel_factor']==.25 and r['antiparallel_factor']==.25))

    pbe_base = baseline('PBE')
    # Average hybrid at fixed states is (1-a) E_PDFT + a E_CASSCF.
    global_slope = (data['energies']-pbe_base)/.75
    prior30 = next(r for r in json.loads(fraction30_file.read_text()) if r['basis']=='jun-cc-pVTZ')
    np.testing.assert_allclose(pbe_base+.05*global_slope, prior30['energies_hartree'], rtol=0, atol=1e-9)
    css_pbe = np.array([r['PBE_parallel'] for r in channels])
    cos_pbe = np.array([r['PBE_antiparallel'] for r in channels])
    exchange_slope = global_slope-(kss-css_pbe)-(kos-cos_pbe)
    request = dict(driver_sha256=sha(Path(__file__)), helper_sha256=sha(Path(__file__).with_name('fit_indole_spin_weights.py')),
                   source_sha256={p.name:sha(p) for p in [scan_file,spin_file,target_file,old_fit_file,fraction30_file]},
                   reference_sha256=sha(wavefile), basis='jun-cc-pVTZ', ncas=9, nelecas=10,
                   weights=[1/3]*3, grids_level=4, constraint='exchange fraction a = CAS parallel coefficient; CAS antiparallel b independent',
                   convention='complementary hybrid weights; PBE exchange unchanged as parent',
                   targets=target_record, pyscf_version=pyscf.__version__, orbital_optimization=False)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'request.json').exists():
        assert json.loads((args.output/'request.json').read_text()) == request
    else:
        (args.output/'request.json').write_text(json.dumps(request, indent=2))
    if (args.output/'result.json').exists():
        print('Completed tied-weight result retained', flush=True)
        return
    fits = []
    for correlation in ['PBE', 'LYP']:
        base = baseline(correlation)
        css = np.array([r[correlation+'_parallel'] for r in channels])
        cos = np.array([r[correlation+'_antiparallel'] for r in channels])
        ss_slope, os_slope = kss-css, kos-cos
        previous = next(r for r in old_fit['fitted_results'] if r['family']=='complementary_hybrid_weights' and r['correlation']==correlation)
        replay = base+(previous['parallel_weight']-.25)*ss_slope+(previous['antiparallel_weight']-.25)*os_slope
        np.testing.assert_allclose([summarize(replay)['Lb_ev'],summarize(replay)['La_ev']], target, rtol=0, atol=1e-8)
        slopes = np.stack([exchange_slope+ss_slope, os_slope], axis=1)
        response = (slopes[1:]-slopes[0])*EV
        base_excitation = (base[1:]-base[0])*EV
        parameters = .25+np.linalg.solve(response, target-base_excitation)
        energies = base+slopes@(parameters-.25)
        np.testing.assert_allclose([summarize(energies)['Lb_ev'],summarize(energies)['La_ev']], target, rtol=0, atol=1e-8)
        assert np.all((parameters>=0)&(parameters<=1))
        inverse = np.linalg.inv(response)
        rounded = [dict(exchange_and_CAS_parallel=a, CAS_antiparallel=b,
                        **summarize(base+slopes@(np.array([a,b])-.25)))
                   for a,b in [(.20,.30),(.21,.30),(.25,.25)]]
        all_tied_slope = slopes.sum(axis=1)
        all_tied_response = (all_tied_slope[1:]-all_tied_slope[0])*EV
        all_tied = .25+float(all_tied_response@(target-base_excitation)/(all_tied_response@all_tied_response))
        all_tied_summary = summarize(base+(all_tied-.25)*all_tied_slope)
        all_tied_residual = np.array([all_tied_summary['Lb_ev'],all_tied_summary['La_ev']])-target
        fit = dict(correlation=correlation, exchange_and_CAS_parallel=float(parameters[0]),
                   CAS_antiparallel=float(parameters[1]), local_exchange_and_parallel=float(1-parameters[0]),
                   local_antiparallel=float(1-parameters[1]), fitted=summarize(energies),
                   response_ev_per_coefficient=response.tolist(), response_condition_number=float(np.linalg.cond(response)),
                   independent_target_plus_minus_0p01_ev_parameter_half_width=(.01*np.sum(abs(inverse),axis=1)).tolist(),
                   rounded_controls=rounded, all_three_tied_control=dict(coefficient=all_tied,
                       prediction=all_tied_summary, rms_ev=float(np.sqrt(np.mean(all_tied_residual**2)))))
        fits.append(fit)
        print('Fitted tied parameters', json.dumps(fit), flush=True)
    (args.output/'fit_before_native_validation.json').write_text(json.dumps(dict(request=request,fits=fits),indent=2))
    basisfile = args.root/'basis/jun-cc-pvtz.gbs'
    geometry = args.root/'indole_published.xyz'
    mol = gto.M(atom='\n'.join(geometry.read_text().splitlines()[2:]), unit='Angstrom',
                basis={e:parse_gaussian.load(str(basisfile),e) for e in ['C','N','H']},
                charge=0,spin=0,max_memory=64000,verbose=4,output=str(args.output/'native.log'))
    mf = scf.RHF(mol)
    mf.__dict__.update(lib.chkfile.load(str(reference/'rhf.chk'),'scf'))
    mf.converged = True
    for fit in fits:
        correlation = fit['correlation']
        point_file = args.output/(correlation+'_native.json')
        if point_file.exists():
            fit['native_validation'] = json.loads(point_file.read_text())
            continue
        a,b = fit['exchange_and_CAS_parallel'],fit['CAS_antiparallel']
        functional = 't'+otfnal.make_scaled_fnal('GGA_X_PBE,GGA_C_'+correlation,
            hyb_x=a,hyb_c=a,fnal_x=1-a,fnal_c=1-a)
        model = mcpdft.CASSCF(mf,functional,9,10,grids_level=4).state_average_([1/3]*3)
        model.mo_coeff,model.mo_energy = data['mo_coeff'].copy(),data['mo_energy'].copy()
        model.ci = list(data['ci'].copy())
        model.e_mcscf,model.e_cas = data['energies'].copy(),data['e_cas'].copy()
        model.fcisolver.e_states = data['energies'].copy()
        model.converged = True
        np.testing.assert_allclose(model.otfnal._numint.rsh_and_hybrid_coeff(model.otfnal.otxc,spin=0)[2], [a,a],rtol=0,atol=1e-12)
        model.compute_pdft_energy_(dump_chk=False)
        cos = np.array([r[correlation+'_antiparallel'] for r in channels])
        corrected = np.asarray(model.e_states)+(b-a)*(kos-cos)
        error = float(np.max(abs(corrected-np.asarray(fit['fitted']['energies_hartree']))))
        np.testing.assert_allclose(corrected,fit['fitted']['energies_hartree'],rtol=0,atol=1e-8)
        np.testing.assert_array_equal(model.mo_coeff,data['mo_coeff'])
        np.testing.assert_array_equal(np.asarray(model.ci),data['ci'])
        validation = dict(native_functional=functional, native_average_energies_hartree=list(model.e_states),
                          corrected=summarize(corrected), max_energy_error_hartree=error,
                          correction='(b-a) times the independently verified opposite-spin cumulant minus on-top channel')
        point_file.write_text(json.dumps(validation,indent=2))
        fit['native_validation'] = validation
        print('Native validation complete',correlation,error,flush=True)
    assert sha(wavefile)==request['reference_sha256']
    (args.output/'result.json').write_text(json.dumps(dict(request=request,host=platform.node(),fits=fits,
        status='Empirical two-target calibration with exchange tied to the CAS parallel coefficient; native average-hybrid evaluation plus explicit antiparallel correction validated. Not a nonempirical derivation or new wavefunction optimization.',
        limitation='Frozen state-specific CASSCF reference and provisional DFT/MRCI targets at a different geometry. No active-space transferability, CMS/L-PDFT Hamiltonian or physical AC spin-channel interpretation is established.'),indent=2))
    print('TIED EXCHANGE/PARALLEL TEST COMPLETE',flush=True)


if __name__=='__main__':
    main()
