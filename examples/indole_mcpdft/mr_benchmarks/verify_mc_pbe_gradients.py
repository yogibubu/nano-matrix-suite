"""Remote, real-integral qualification of the common-reference MC gradients."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
from pyscf import ao2mo, fci, gto, lib, mcpdft, scf
from pyscf.gto.basis import parse_gaussian
from mc_pbe_gradients import (energy_and_gradient, index, index_ci_derivative,
                              kos_data, kos_ci_derivative, stoll_eval_xc,
                              _PropertyGradient)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def host_check():
    import subprocess
    name = platform.node()
    mac = platform.system() == 'Darwin' and subprocess.check_output(
        ['sysctl', '-n', 'hw.model'], text=True).strip() == 'Mac15,14'
    if not (name == 'oracle.sns.it' or mac):
        raise RuntimeError('Electronic calculations are restricted to Oracle or Mac Studio.')
    return name


def make_reference(mol, folder, guess=None):
    folder.mkdir(parents=True, exist_ok=True)
    mol = mol.copy()
    mol.verbose = 4
    mol.output = str(folder/'native.log')
    mol.stdout = open(mol.output, 'a')
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.chkfile = str(folder/'rhf.chk')
    mf.kernel()
    assert mf.converged
    model = mcpdft.CASSCF(mf, 'tPBE', 2, 2, grids_level=4)
    model.fcisolver = fci.direct_spin0.FCI(mol)
    model.fcisolver.conv_tol = 1e-12
    model = model.state_average_([1/3]*3)
    model.conv_tol = 1e-11
    model.conv_tol_grad = 1e-8
    model.max_cycle_macro = 80
    model.ah_lindep = 1e-18
    model.ah_conv_tol = 1e-16
    model.chkfile = str(folder/'casscf.chk')
    checkpoint = folder/'casscf.chk'
    if checkpoint.exists():
        saved = lib.chkfile.load(str(checkpoint), 'mcscf')
        model = model.newton()
        model.kernel(saved['mo_coeff'])
    elif guess is None:
        model.kernel()
    else:
        from pyscf.mcscf.addons import project_init_guess
        mo = project_init_guess(model, guess.mo_coeff, prev_mol=guess.mol)
        model.kernel(mo, ci0=guess.ci)
    if not model.converged:
        model = model.newton()
        model.kernel(model.mo_coeff, ci0=model.ci)
    assert model.converged
    if not hasattr(model, 'e_mcscf'):
        reference = model
        model = mcpdft.CASSCF(mf, 'tPBE', 2, 2, grids_level=4).state_average_([1/3]*3)
        model.mo_coeff = reference.mo_coeff.copy()
        model.ci = [c.copy() for c in reference.ci]
        import copy
        model.fcisolver = copy.deepcopy(reference.fcisolver)
        model.e_mcscf = np.asarray(reference.fcisolver.e_states)
        model.e_cas = np.asarray(reference.e_cas)
        model.converged = True
        model.conv_tol = reference.conv_tol
        model.conv_tol_grad = reference.conv_tol_grad
        model.max_cycle_macro = reference.max_cycle_macro
    np.savez(folder/'wavefunction.npz', mo_coeff=model.mo_coeff,
             ci=np.asarray(model.ci), energies=model.e_mcscf)
    return model


def primitives(mc):
    # Independent normalized-CI directional differences, with an intentionally
    # correlated singlet not selected by any excitation energy.
    rng = np.random.default_rng(62524)
    c = rng.normal(size=(2, 2)); c = c+c.T; c /= np.linalg.norm(c)
    direction = rng.normal(size=c.shape); direction += direction.T
    direction -= np.vdot(c, direction)*c; direction /= np.linalg.norm(direction)
    eri = ao2mo.restore(1, mc.get_h2eff(), mc.ncas)
    delta = 1e-5
    plus = c+delta*direction; plus /= np.linalg.norm(plus)
    minus = c-delta*direction; minus /= np.linalg.norm(minus)
    checks = {}
    for label, func, deriv in [('Kos', lambda c: kos_data(mc, c, eri)[0],
                                kos_ci_derivative(mc, c, eri)),
                               ('index', lambda c: index(mc, c), index_ci_derivative(mc, c))]:
        fd = (func(plus)-func(minus))/(2*delta)
        analytic = float(np.vdot(deriv, direction))
        checks[label] = dict(analytic=analytic, finite_difference=fd, error=abs(analytic-fd))
        assert abs(analytic-fd) < 1e-8, checks
    # Stoll first derivatives along density and Cartesian-gradient variations.
    rho = np.array([[[.3], [.04], [.01], [.02]], [[.2], [-.03], [.02], [.01]]])
    dr = rng.normal(size=rho.shape)*.02
    evaluate = stoll_eval_xc(.8, .91, .73)
    result = evaluate(None, rho)
    vrho, vsigma = result[1][:2]
    dsigma = np.array([2*np.sum(rho[0, 1:]*dr[0, 1:], axis=0),
                       np.sum(rho[0, 1:]*dr[1, 1:]+rho[1, 1:]*dr[0, 1:], axis=0),
                       2*np.sum(rho[1, 1:]*dr[1, 1:], axis=0)]).T
    analytic = float(np.sum(vrho*dr[:, 0].T)+np.sum(vsigma*dsigma))
    def density_energy(value):
        return float((evaluate(None, value, deriv=0)[0]*value[:, 0].sum(axis=0)).sum())
    fd = (density_energy(rho+delta*dr)-density_energy(rho-delta*dr))/(2*delta)
    checks['Stoll'] = dict(analytic=analytic, finite_difference=fd, error=abs(analytic-fd))
    assert abs(analytic-fd) < 1e-8, checks
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('basis', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--compare-owner', type=Path)
    parser.add_argument('--molecule', choices=['h2', 'water'], default='h2')
    args = parser.parse_args()
    host = host_check(); lib.num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    request = dict(host=host, basis_sha256=sha(args.basis), driver_sha256=sha(__file__),
                   gradient_owner_sha256=sha(Path(__file__).with_name('mc_pbe_gradients.py')),
                   molecule=args.molecule,
                   separate_adjoint_source_sha256=sha(args.compare_owner) if args.compare_owner else None,
                   basis='jun-cc-pVTZ', grid_level=4, CASSCF=[2, 2], states=3,
                   weights=[1/3]*3, nuclear_steps_bohr=[.002, .001],
                   gradient_absolute_tolerance=2e-6,
                   AH_linear_dependence=1e-18, AH_tolerance=1e-16,
                   purpose='Derivative qualification only; not a molecular accuracy benchmark')
    (args.output/'request.json').write_text(json.dumps(request, indent=2)+'\n')
    elements = ['H'] if args.molecule == 'h2' else ['H', 'O']
    basis = {e: parse_gaussian.load(str(args.basis), e) for e in elements}
    atoms = 'H 0 0 0; H 0 0 1.7' if args.molecule == 'h2' else 'O 0 0 0; H 1.5 0 1.1; H -1.45 0 1.05'
    mol = gto.M(atom=atoms, unit='Bohr', basis=basis,
                verbose=0, max_memory=8000, symmetry=False)
    reference = make_reference(mol, args.output/'reference')
    checks = primitives(reference)
    (args.output/'primitives.json').write_text(json.dumps(checks, indent=2)+'\n')
    print('PRIMITIVES_PASS', checks, flush=True)
    analytic = []
    for state in range(3):
        energy, gradient, info = energy_and_gradient(reference, state)
        if args.compare_owner:
            import importlib.util
            spec = importlib.util.spec_from_file_location('separate_adjoint_reference', args.compare_owner)
            legacy = importlib.util.module_from_spec(spec); spec.loader.exec_module(legacy)
            old_e, old_g, _ = legacy.energy_and_gradient(reference, state)
            np.testing.assert_allclose(energy, old_e, atol=1e-12, rtol=0)
            np.testing.assert_allclose(gradient, old_g, atol=5e-8, rtol=0)
            info['separate_adjoint_energy_error'] = abs(energy-old_e)
            info['separate_adjoint_gradient_error'] = float(abs(gradient-old_g).max())
        analytic.append(dict(energy=energy, gradient=gradient.tolist(), info=info,
                             Kos_gradient=_PropertyGradient(reference, state, 'kos').kernel().tolist(),
                             index_gradient=_PropertyGradient(reference, state, 'index').kernel().tolist()))
        (args.output/'analytic.json').write_text(json.dumps(analytic, indent=2)+'\n')
        print('ANALYTIC_STATE', state, energy, gradient.tolist(), info, flush=True)
    differences = []
    for step in [.002, .001]:
        energies = []
        properties = []
        for sign in [-1, 1]:
            xyz = mol.atom_coords(); xyz[1, 2] += sign*step
            shifted = mol.set_geom_(xyz, unit='Bohr', inplace=False)
            obj = make_reference(shifted, args.output/f'displaced_{step}_{sign}', reference)
            energies.append([energy_and_gradient(obj, s, with_gradient=False)[0] for s in range(3)])
            properties.append([[kos_data(obj, c)[0], index(obj, c)] for c in obj.ci])
        fd = (np.array(energies[1])-energies[0])/(2*step)
        exact = np.array([row['gradient'][1][2] for row in analytic])
        errors = abs(fd-exact)
        differences.append(dict(step_bohr=step, finite_difference=fd.tolist(),
                                analytic=exact.tolist(), errors=errors.tolist()))
        property_fd = (np.array(properties[1])-properties[0])/(2*step)
        property_exact = np.array([[r['Kos_gradient'][1][2], r['index_gradient'][1][2]]
                                   for r in analytic])
        differences[-1]['property_errors'] = abs(property_fd-property_exact).tolist()
        print('NUCLEAR_DIFFERENCES', differences[-1], flush=True)
    assert max(differences[-1]['errors']) < 2e-6
    assert np.max(differences[-1]['property_errors']) < 2e-6
    for row in analytic:
        assert np.max(abs(np.array(row['gradient']).sum(axis=0))) < 1e-7
    result = dict(status='PASS', request=request, primitives=checks,
                  analytic=analytic, differences=differences)
    (args.output/'qualification.json').write_text(json.dumps(result, indent=2)+'\n')
    print('MC_PBE_ANALYTIC_GRADIENT_PASS', flush=True)


if __name__ == '__main__':
    main()
