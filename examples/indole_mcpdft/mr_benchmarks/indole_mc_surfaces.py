"""Checkpoint-preserving indole reference and surface calculations."""
import copy
import json
from pathlib import Path
import numpy as np
from pyscf import fci, gto, lib, mcscf, mcpdft, scf
from verify_mc_pbe_gradients import host_check, sha


def load_reference(folder, log):
    host_check()
    folder = Path(folder)
    mol = lib.chkfile.load_mol(str(folder/'rhf.chk'))
    mol.max_memory = 24000
    mol.verbose = 4
    mol.output = str(log)
    mol.stdout = open(log, 'a')
    mf = scf.RHF(mol)
    mf.__dict__.update(lib.chkfile.load(str(folder/'rhf.chk'), 'scf'))
    mf.converged = True
    data = np.load(folder/'wavefunction.npz')
    model = mcpdft.CASSCF(mf, 'tPBE', 9, 10, grids_level=4).state_average_([1/3]*3)
    model.mo_coeff = data['mo_coeff'].copy()
    model.ci = list(data['ci'].copy())
    model.e_mcscf = data['energies'].copy()
    model.e_cas = data['e_cas'].copy()
    model.fcisolver.e_states = model.e_mcscf.copy()
    model.converged = True
    model.max_memory = 24000
    model.max_cycle_macro = 60
    return model


def save_reference(mc, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lib.chkfile.dump_mol(mc.mol, str(folder/'rhf.chk'))
    lib.chkfile.dump(str(folder/'rhf.chk'), 'scf', dict(e_tot=mc._scf.e_tot,
                    mo_coeff=mc._scf.mo_coeff, mo_occ=mc._scf.mo_occ,
                    mo_energy=mc._scf.mo_energy))
    np.savez(folder/'wavefunction.npz', mo_coeff=mc.mo_coeff,
             ci=np.asarray(mc.ci), energies=mc.e_mcscf, e_cas=mc.e_cas)


def displaced_reference(previous, xyz_bohr, folder):
    """Same common CAS, state weights and singlets at a new geometry.

    Initial orbitals are projected from the previous converged checkpoint.
    The physical states are followed by transition densities, not their energy
    separation. Checkpoints at every completed point permit exact resumption.
    """
    host_check()
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    mol = previous.mol.set_geom_(xyz_bohr, unit='Bohr', inplace=False)
    mol.output = str(folder/'native.log'); mol.stdout = open(mol.output, 'a')
    if (folder/'complete.json').exists():
        note = json.loads((folder/'complete.json').read_text())
        if np.max(abs(np.array(note['coordinates_bohr'])-xyz_bohr)) > 1e-12:
            raise ValueError('Existing point belongs to a different geometry.')
        if sha(folder/'wavefunction.npz') != note['wavefunction_sha256']:
            raise ValueError('Saved point fingerprint mismatch.')
        return load_reference(folder, folder/'native.log')
    mf = scf.RHF(mol); mf.conv_tol = 1e-11
    mf.chkfile = str(folder/'rhf.chk')
    dm = scf.addons.project_dm_nr2nr(previous.mol, previous._scf.make_rdm1(), mol)
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError('Displaced RHF reference did not converge.')
    ref = mcscf.CASSCF(mf, 9, 10)
    ref.fcisolver = fci.addons.fix_spin_(fci.direct_spin1.FCI(mol), ss=0)
    ref.fcisolver.conv_tol = 1e-11
    ref = ref.state_average_([1/3]*3)
    # Use the same coupled Newton precision as the qualified/refined center.
    # The electronic model, selected states and prescribed thresholds remain
    # unchanged; this avoids accepting a stalled inner AH solve as convergence.
    ref = ref.newton()
    ref.ah_lindep = 1e-18; ref.ah_conv_tol = 1e-16
    ref.conv_tol = 1e-10; ref.conv_tol_grad = 1e-7
    ref.max_cycle_macro = 60
    ref.chkfile = str(folder/'casscf.chk')
    from pyscf.mcscf.addons import project_init_guess
    mo = project_init_guess(ref, previous.mo_coeff, prev_mol=previous.mol)
    if Path(ref.chkfile).exists():
        old = lib.chkfile.load(ref.chkfile, 'mcscf')
        mo = old['mo_coeff']
    ref.kernel(mo, ci0=previous.ci)
    if not ref.converged:
        raise RuntimeError('Displaced SA-CASSCF did not converge; checkpoint preserved.')
    # Keep one explicitly tracked S0/Lb/La ordering at every point.
    old_active = previous.mo_coeff[:, previous.ncore:previous.ncore+9]
    new_active = ref.mo_coeff[:, ref.ncore:ref.ncore+9]
    cross = old_active.T@gto.intor_cross('int1e_ovlp', previous.mol, mol)@new_active
    old_t = [sum(fci.direct_spin1.trans_rdm1s(previous.ci[0], c, 9, (5, 5)))
             for c in previous.ci[1:]]
    new_t = [sum(fci.direct_spin1.trans_rdm1s(ref.ci[0], c, 9, (5, 5))) for c in ref.ci[1:]]
    scores = np.array([[abs(np.einsum('pq,pq', t, cross@u@cross.T))**2 /
                        (np.vdot(t, t).real*np.vdot(u, u).real) for u in new_t] for t in old_t])
    order = [0, 1, 2] if scores.trace() >= scores[0, 1]+scores[1, 0] else [0, 2, 1]
    if min(scores[i, order[i+1]-1] for i in range(2)) < .7:
        raise RuntimeError('Transition-density state following is ambiguous.')
    model = mcpdft.CASSCF(mf, 'tPBE', 9, 10, grids_level=4).state_average_([1/3]*3)
    model.mo_coeff = ref.mo_coeff.copy()
    model.ci = [ref.ci[i].copy() for i in order]
    model.e_mcscf = np.asarray(ref.fcisolver.e_states)[order]
    # e_cas is the SA active energy; reconstruct per-root values consistently.
    _, core = ref.get_h1eff()
    model.e_cas = model.e_mcscf-core
    model.fcisolver = copy.deepcopy(ref.fcisolver)
    model.fcisolver.e_states = model.e_mcscf.copy()
    model.converged = True
    model.max_memory = previous.max_memory; model.max_cycle_macro = ref.max_cycle_macro
    save_reference(model, folder)
    (folder/'complete.json').write_text(json.dumps(dict(coordinates_bohr=xyz_bohr.tolist(),
        wavefunction_sha256=sha(folder/'wavefunction.npz'), state_overlap=scores.tolist(),
        state_order=order, CASSCF_converged=True), indent=2)+'\n')
    return model
