"""Approved 1e-7 orbital-gradient refinement, preserving the original CAS."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from pyscf import fci, lib, mcscf, mcpdft
from indole_mc_surfaces import load_reference, save_reference
from verify_mc_pbe_gradients import host_check, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument('reference', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--resume-checkpoint', type=Path)
    a = p.parse_args(); host = host_check(); lib.num_threads(8)
    a.output.mkdir(parents=True, exist_ok=True)
    original = sha(a.reference/'wavefunction.npz')
    request = dict(driver_sha256=sha(__file__), source_wavefunction_sha256=original,
                   helper_sha256=sha(Path(__file__).with_name('indole_mc_surfaces.py')),
                   CAS=[10, 9], weights=[1/3]*3, basis='jun-cc-pVTZ from unchanged checkpoint',
                   CASSCF_energy_tolerance=1e-8, CASSCF_orbital_gradient_tolerance=1e-7,
                   FCI_tolerance=1e-10, max_macro_cycles=60,
                   solver='coupled second-order CASSCF, as in the derivative qualification',
                   AH_linear_dependence=1e-18, AH_tolerance=1e-16,
                   resume_checkpoint_sha256=sha(a.resume_checkpoint) if a.resume_checkpoint else None,
                   RHF_recalculated=False, geometry_changed=False,
                   approval='Explicit user approval to refine to |g| < 1e-7 and preserve original')
    identity = a.output/'request.json'
    if identity.exists():
        assert json.loads(identity.read_text()) == request
    else:
        identity.write_text(json.dumps(request, indent=2)+'\n')
    if (a.output/'result.json').exists():
        record = json.loads((a.output/'result.json').read_text())
        assert record['status'] == 'PASS'
        assert record['wavefunction_sha256'] == sha(a.output/'wavefunction.npz')
        print('Refined reference retained', flush=True); return
    previous = load_reference(a.reference, a.output/'native.log')
    ref = mcscf.CASSCF(previous._scf, 9, 10)
    ref.fcisolver = fci.addons.fix_spin_(fci.direct_spin1.FCI(ref.mol), ss=0)
    ref.fcisolver.conv_tol = 1e-10
    ref = ref.state_average_([1/3]*3)
    ref.conv_tol = 1e-8; ref.conv_tol_grad = 1e-7; ref.max_cycle_macro = 60
    ref = ref.newton()
    ref.ah_lindep = 1e-18; ref.ah_conv_tol = 1e-16
    ref.chkfile = str(a.output/'casscf.chk')
    mo, ci = previous.mo_coeff.copy(), previous.ci
    if Path(ref.chkfile).exists():
        mo = lib.chkfile.load(ref.chkfile, 'mcscf/mo_coeff')
    elif a.resume_checkpoint:
        mo = lib.chkfile.load(str(a.resume_checkpoint), 'mcscf/mo_coeff')
    last = {}
    def callback(env):
        for key in ['imacro', 'norm_gorb', 'norm_gall']:
            if key in env:
                last[key] = float(env[key])
        (a.output/'progress.json').write_text(json.dumps(last)+'\n')
    ref.kernel(mo, ci0=ci, callback=callback)
    if not ref.converged:
        raise RuntimeError('Refinement not converged; source and current checkpoints preserved.')
    model = mcpdft.CASSCF(previous._scf, 'tPBE', 9, 10, grids_level=4).state_average_([1/3]*3)
    model.mo_coeff = ref.mo_coeff.copy(); model.ci = [c.copy() for c in ref.ci]
    model.fcisolver = copy.deepcopy(ref.fcisolver)
    model.e_mcscf = np.asarray(ref.fcisolver.e_states)
    _, core = ref.get_h1eff()
    model.e_cas = model.e_mcscf-core
    model.converged = True
    save_reference(model, a.output)
    spins = [float(fci.spin_op.spin_square(c, 9, (5, 5))[0]) for c in model.ci]
    assert max(abs(s) for s in spins) < 1e-7
    np.testing.assert_array_equal(model.mol.atom_coords(), previous.mol.atom_coords())
    assert sha(a.reference/'wavefunction.npz') == original
    report = dict(status='PASS', host=host, request=request,
                  wavefunction_sha256=sha(a.output/'wavefunction.npz'),
                  original_energies_hartree=np.asarray(previous.e_mcscf).tolist(),
                  refined_energies_hartree=model.e_mcscf.tolist(),
                  CASSCF_energy_change_hartree=(model.e_mcscf-previous.e_mcscf).tolist(),
                  spin_squared=spins, final_iteration=last,
                  original_reference_unchanged=True)
    (a.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print('INDOLE_REFERENCE_REFINED', report, flush=True)


if __name__ == '__main__':
    main()
