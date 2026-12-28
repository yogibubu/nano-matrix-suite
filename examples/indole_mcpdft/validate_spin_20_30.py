"""Validate the user-selected 20/30 pilot and the arithmetic-mean constraint."""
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

from fit_indole_spin_weights import sha, summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    fit_file = args.root/'tied_exchange_parallel_jun/fit_before_native_validation.json'
    checked_file = args.root/'tied_exchange_parallel_jun/PBE_native.json'
    scan_file = args.root/'independent_spin_scaling_jun/result.json'
    spin_file = args.root/'spin_pbe_controls_jun/result.json'
    fits = json.loads(fit_file.read_text())
    assert json.loads(checked_file.read_text())['max_energy_error_hartree']<1e-8
    scan = json.loads(scan_file.read_text())
    spin = json.loads(spin_file.read_text())
    reference = args.root/'mc25_basis_active/junccpvtz'
    wavefile = reference/'wavefunction.npz'
    assert sha(wavefile)==scan['request']['reference_sha256']
    target_record = fits['request']['targets']
    target = np.array([target_record['Lb_ev'],target_record['La_ev']])
    args.output.mkdir(parents=True,exist_ok=True)
    request = dict(driver_sha256=sha(Path(__file__)),reference_sha256=sha(wavefile),
                   inputs_sha256={x.name:sha(x) for x in [fit_file,checked_file,scan_file,spin_file]},
                   selected_by_user=dict(exchange=.2,CAS_parallel=.2,CAS_antiparallel=.3),
                   arithmetic_CAS_mean=.25,local_exchange=.8,local_parallel=.8,local_antiparallel=.7,
                   native_control='PBE exchange and PBE correlation',pyscf_version=pyscf.__version__,
                   targets=target_record,orbital_optimization=False)
    if (args.output/'request.json').exists():
        assert json.loads((args.output/'request.json').read_text())==request
    else:
        (args.output/'request.json').write_text(json.dumps(request,indent=2))
    if (args.output/'result.json').exists():
        print('Completed 20/30 control retained',flush=True)
        return
    mean_fits = []
    for fit in fits['fits']:
        correlation = fit['correlation']
        response = np.asarray(fit['response_ev_per_coefficient'])
        baseline = next(r for r in scan['rows'] if r['family']=='complementary_hybrid_weights'
                        and r['correlation']==correlation and r['parallel_factor']==.25 and r['antiparallel_factor']==.25)
        base = np.array([baseline['Lb_ev'],baseline['La_ev']])
        direction = -response[:,0]+response[:,1]
        delta = float(direction@(target-base)/(direction@direction))
        np.testing.assert_allclose(delta,np.linalg.lstsq(direction[:,None],target-base,rcond=None)[0][0],rtol=0,atol=1e-12)
        residual = base+delta*direction-target
        np.testing.assert_allclose(direction@residual,0,rtol=0,atol=1e-10)
        mean_fits.append(dict(correlation=correlation,delta=delta,exchange_and_CAS_parallel=.25-delta,
                              CAS_antiparallel=.25+delta,predicted_excitations_ev=(base+delta*direction).tolist(),
                              gap_ev=float((base+delta*direction)[1]-(base+delta*direction)[0]),
                              rms_ev=float(np.sqrt(np.mean(residual**2))),
                              fitted_parameters=1,observations=2,residual_degrees_of_freedom=1))
    (args.output/'mean_constraint_fit.json').write_text(json.dumps(mean_fits,indent=2))
    print('Arithmetic-mean constrained fits',json.dumps(mean_fits),flush=True)
    data = np.load(wavefile)
    mol = gto.M(atom='\n'.join((args.root/'indole_published.xyz').read_text().splitlines()[2:]),unit='Angstrom',
                basis={e:parse_gaussian.load(str(args.root/'basis/jun-cc-pvtz.gbs'),e) for e in ['C','N','H']},
                charge=0,spin=0,max_memory=64000,verbose=4,output=str(args.output/'native.log'))
    mf = scf.RHF(mol)
    mf.__dict__.update(lib.chkfile.load(str(reference/'rhf.chk'),'scf'))
    mf.converged = True
    functional = 't'+otfnal.make_scaled_fnal('PBE',hyb_x=.2,hyb_c=.2,fnal_x=.8,fnal_c=.8)
    model = mcpdft.CASSCF(mf,functional,9,10,grids_level=4).state_average_([1/3]*3)
    model.mo_coeff,model.mo_energy = data['mo_coeff'].copy(),data['mo_energy'].copy()
    model.ci = list(data['ci'].copy())
    model.e_mcscf,model.e_cas = data['energies'].copy(),data['e_cas'].copy()
    model.fcisolver.e_states = data['energies'].copy()
    model.converged = True
    np.testing.assert_allclose(model.otfnal._numint.rsh_and_hybrid_coeff(model.otfnal.otxc,spin=0)[2],[.2,.2],rtol=0,atol=1e-12)
    model.compute_pdft_energy_(dump_chk=False)
    kos = np.array([x['opposite_spin_cumulant_interaction_hartree'] for x in spin['spin_interaction_diagnostics']])
    cos = np.array([x['PBE_antiparallel'] for x in scan['on_top_channels']])
    corrected = np.asarray(model.e_states)+.1*(kos-cos)
    pbe_fit = next(f for f in fits['fits'] if f['correlation']=='PBE')
    expected = next(r for r in pbe_fit['rounded_controls'] if r['exchange_and_CAS_parallel']==.2 and r['CAS_antiparallel']==.3)
    error = float(np.max(abs(corrected-np.asarray(expected['energies_hartree']))))
    np.testing.assert_allclose(corrected,expected['energies_hartree'],rtol=0,atol=1e-8)
    np.testing.assert_array_equal(model.mo_coeff,data['mo_coeff'])
    np.testing.assert_array_equal(np.asarray(model.ci),data['ci'])
    assert sha(wavefile)==request['reference_sha256']
    result = dict(request=request,host=platform.node(),native_functional=functional,
                  native_average_energies_hartree=list(model.e_states),selected_point=summarize(corrected),
                  max_native_recombination_error_hartree=error,mean_constraint_fits=mean_fits,
                  interpretation='The arithmetic mean of the CAS coefficients is 25%; exchange is 20%. Different channel energies mean this is not a uniform 25% energy mixture. The 20/30 point is user-selected, not the least-squares optimum of the mean-constrained model.',
                  limitation='Frozen state-specific empirical pilot, unchanged spin convention and provisional different-geometry DFT/MRCI targets. No transferability, nonempirical AC derivation or multistate Hamiltonian qualification.')
    (args.output/'result.json').write_text(json.dumps(result,indent=2))
    print('Native 20/30 validation complete',json.dumps(result['selected_point']),error,flush=True)


if __name__=='__main__':
    main()
