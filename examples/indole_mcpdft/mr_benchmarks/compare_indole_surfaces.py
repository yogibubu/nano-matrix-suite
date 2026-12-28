"""Indole S0/Lb/La geometry and harmonic-frequency comparison.

Each invocation owns one surface and preserves every electronic point.
MC production requires the independent indole finite-difference qualification.
H20 means 20% HF, 80% PBE exchange and full PBE correlation throughout.
H20 excited surfaces use the explicitly requested singlet Tamm-Dancoff approximation.
"""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from pyscf import dft, fci, gto, lib
from pyscf.geomopt import addons, geometric_solver
from pyscf.hessian import thermo
from mc_pbe_gradients import energy_and_gradient
from indole_mc_surfaces import load_reference, displaced_reference
from verify_mc_pbe_gradients import host_check, sha

H20 = '0.2*HF+0.8*GGA_X_PBE,GGA_C_PBE'
LABELS = ['S0', 'Lb', 'La']


def _transition_matrices(reference):
    active = reference.mo_coeff[:, reference.ncore:reference.ncore+reference.ncas]
    return [active@sum(fci.direct_spin1.trans_rdm1s(reference.ci[0], ci, 9, (5, 5)))@active.T
            for ci in reference.ci[1:]]


class Surface:
    def __init__(self, reference, kind, state, folder, initial_analytic=None):
        self.reference = reference
        self.kind, self.state, self.folder = kind, state, folder
        self.origin = reference
        self.transitions = _transition_matrices(reference)
        self.mf = None
        self.initial_analytic = initial_analytic

    def __call__(self, mol):
        coordinates = mol.atom_coords()
        import hashlib
        key = hashlib.sha256(coordinates.astype('<f8').tobytes()).hexdigest()
        folder = self.folder/'points'/key
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder/'result.json'
        if dest.exists():
            record = json.loads(dest.read_text())
            self.last_info = record['info']
            if self.kind == 'MC':
                self.reference = load_reference(folder/'reference', folder/'reference/native.log')
            return record['energy_hartree'], np.asarray(record['gradient'])
        if self.kind == 'MC':
            if np.max(abs(coordinates-self.reference.mol.atom_coords())) < 1e-12:
                ref = self.reference
                from indole_mc_surfaces import save_reference
                save_reference(ref, folder/'reference')
            else:
                ref = displaced_reference(self.reference, coordinates, folder/'reference')
            if self.initial_analytic is not None and np.max(abs(coordinates-self.origin.mol.atom_coords()))<1e-12:
                energy=float(self.initial_analytic['energy_hartree']);gradient=np.asarray(self.initial_analytic['gradient']);info=dict(self.initial_analytic['info'],reused_qualified_reference_gradient=True)
            else:
                energy, gradient, info = energy_and_gradient(ref, self.state)
            self.reference = ref
        else:
            mol = mol.copy(); mol.output = str(folder/'native.log')
            mol.stdout = open(mol.output, 'a')
            mf = dft.RKS(mol); mf.xc = H20; mf.grids.level = 4
            mf.conv_tol = 1e-11; mf.max_cycle = 100
            mf.chkfile = str(folder/'h20.chk')
            if Path(mf.chkfile).exists():
                dm = mf.init_guess_by_chkfile(mf.chkfile)
            elif self.mf is not None:
                from pyscf import scf
                dm = scf.addons.project_dm_nr2nr(self.mf.mol, self.mf.make_rdm1(), mol)
            else:
                from pyscf import scf
                dm = scf.addons.project_dm_nr2nr(self.origin.mol, self.origin._scf.make_rdm1(), mol)
            scf_marker=folder/'scf_complete.json'
            if scf_marker.exists():
                saved=json.loads(scf_marker.read_text());assert saved['functional']==H20
                np.testing.assert_allclose(lib.chkfile.load_mol(mf.chkfile).atom_coords(),mol.atom_coords(),rtol=0,atol=1e-10)
                mf.__dict__.update(lib.chkfile.load(mf.chkfile,'scf'));mf.converged=True
            else:
                mf.kernel(dm0=dm)
                if mf.converged:scf_marker.write_text(json.dumps(dict(functional=H20,energy_hartree=float(mf.e_tot)))+'\n')
            if not mf.converged:
                raise RuntimeError('H20 SCF not converged; checkpoint retained.')
            import os
            shared_cache = os.environ.get('INDOLE_TDA_CACHE')
            if shared_cache and self.state != 0:
                from indole_tda_cache import canonicalize_scf
                canonicalize_scf(mf, shared_cache)
            self.mf = mf
            energy = float(mf.e_tot)
            info = dict(functional=H20)
            if self.state == 0:
                gradient = mf.nuc_grad_method().kernel()
            else:
                td = mf.TDA(); td.nstates = 4
                td.conv_tol = 1e-8; td.max_cycle = 100
                # Preserve the native TD checkpoint and resume its amplitudes.
                old_xy = lib.chkfile.load(mf.chkfile, 'tddft/xy')
                x0 = None if old_xy is None else np.asarray([x.ravel() for x, y in old_xy])
                if shared_cache:
                    from indole_tda_cache import solve
                    solve(td, shared_cache, x0=x0)
                else:
                    td.kernel(x0=x0)
                if not np.all(td.converged):
                    raise RuntimeError('H20 TDA did not converge; amplitudes retained.')
                occ = mf.mo_coeff[:, mf.mo_occ > 0]; vir = mf.mo_coeff[:, mf.mo_occ == 0]
                matrices = [vir@(x+y).T@occ.T for x, y in td.xy]
                snew = mol.intor('int1e_ovlp')
                scross = gto.intor_cross('int1e_ovlp', self.origin.mol, mol)
                sold = self.origin._scf.get_ovlp()
                def inner(t, u, s):
                    return float(np.einsum('ij,ji->', t.T@s, u@s.T))
                scores = np.array([[inner(t, u, scross)**2 /
                    (inner(t, t, sold)*inner(u, u, snew)) for u in matrices] for t in self.transitions])
                ranking = sorted((sum(scores[i, order[i]] for i in range(2)), order)
                                 for order in itertools.permutations(range(4), 2))
                margin = ranking[-1][0]-ranking[-2][0]
                if margin <= 1e-3:
                    raise RuntimeError('Ambiguous H20 Lb/La character assignment.')
                root = ranking[-1][1][self.state-1]
                energy += float(td.e[root])
                gradient = td.nuc_grad_method().kernel(state=root+1)
                info.update(root=root, excitation_hartree=float(td.e[root]),
                            assignment_scores=scores.tolist(), assignment_margin=margin,
                            excitation_method='TDA-H20, four singlet roots')
        record = dict(energy_hartree=energy, gradient=gradient.tolist(),
                      coordinates_bohr=coordinates.tolist(), method=self.kind,
                      state=LABELS[self.state], info=info)
        dest.write_text(json.dumps(record, indent=2)+'\n')
        self.last_info = info
        print('SURFACE_POINT', self.kind, LABELS[self.state], key[:12], energy,
              float(abs(gradient).max()), flush=True)
        return energy, gradient


def main():
    p = argparse.ArgumentParser()
    p.add_argument('reference', type=Path)
    p.add_argument('kind', choices=['H20', 'MC'])
    p.add_argument('state', choices=LABELS)
    p.add_argument('output', type=Path)
    p.add_argument('--qualification', type=Path)
    p.add_argument('--response-max-cycle',type=int,choices=[60,240],default=60)
    a = p.parse_args()
    import os
    if os.environ.get('INDOLE_EXACT_RESOURCES'):
        from run_indole_cached import configure
        configure(json.loads(os.environ['INDOLE_EXACT_RESOURCES']))
    host = host_check(); lib.num_threads(8)
    a.output.mkdir(parents=True, exist_ok=True)
    owner = Path(__file__).with_name('mc_pbe_gradients.py')
    if a.kind == 'MC':
        if a.response_max_cycle==240:
            import mc_pbe_gradients as gradient_owner
            from resume_indole_gradient_response import configure_response_iterations
            configure_response_iterations(gradient_owner,240,a.output/'response_vectors')
        if a.qualification is None:
            raise ValueError('MC production requires the indole gradient qualification.')
        gate = json.loads(a.qualification.read_text())
        assert gate['status'] == 'PASS'
        assert gate['request']['source_sha256'] == sha(owner)
    request = dict(driver_sha256=sha(__file__), gradient_owner_sha256=sha(owner),
                   helper_sha256=sha(Path(__file__).with_name('indole_mc_surfaces.py')),
                   host=host, method=a.kind, state=a.state, basis='jun-cc-pVTZ',
                   source_wavefunction_sha256=sha(a.reference/'wavefunction.npz'),
                   grid_level=4, CASSCF=[10, 9], common_weights=[1/3]*3,
                   H20=H20, H20_excited_model='TDA',response_max_cycle=a.response_max_cycle if a.kind=='MC' else None, finite_difference_hessian_step_bohr=.001,
                   geometric=dict(convergence_energy=1e-7, convergence_grms=3e-5,
                       convergence_gmax=4.5e-5, convergence_drms=1.2e-4,
                       convergence_dmax=1.8e-4, maxsteps=100),
                   Hessian_antisymmetry_limit=1e-3,
                   qualification_sha256=sha(a.qualification) if a.qualification else None,
                   interpretation='Adiabatic state-specific harmonic surfaces; not a qualified coupled vibronic spectrum')
    request_file = a.output/'request.json'
    if request_file.exists():
        assert json.loads(request_file.read_text()) == request
    else:
        request_file.write_text(json.dumps(request, indent=2)+'\n')
    if (a.output/'result.json').exists():
        print('Completed surface retained', flush=True); return
    reference = load_reference(a.reference, a.output/'reference.log')
    state = LABELS.index(a.state)
    initial_analytic=None
    if a.kind=='MC':
        analytic_file=a.qualification.parent/'analytic.json'
        if analytic_file.exists():
            analytic=json.loads(analytic_file.read_text())
            assert analytic['gradient_owner_sha256']==sha(owner)
            assert analytic['wavefunction_sha256']==sha(a.reference/'wavefunction.npz')
            initial_analytic=next(row for row in analytic['states'] if row['state']==state)
    surface = Surface(reference, a.kind, state, a.output,initial_analytic)
    geom_file = a.output/'optimized.json'
    if geom_file.exists():
        geom = json.loads(geom_file.read_text())
        mol = reference.mol.set_geom_(geom['coordinates_bohr'], unit='Bohr', inplace=False)
    else:
        # Resume at the latest completed optimizer point, preserving all prior
        # electronic work. geomeTRIC still determines convergence itself.
        progress = a.output/'geometry_progress.json'
        mol = reference.mol
        if progress.exists():
            mol = mol.set_geom_(json.loads(progress.read_text())['coordinates_bohr'],
                                unit='Bohr', inplace=False)
        def callback(env):
            m = env['mol']
            progress.write_text(json.dumps(dict(coordinates_bohr=m.atom_coords().tolist()))+'\n')
        method = addons.as_pyscf_method(mol, surface)
        converged, mol = geometric_solver.kernel(method, callback=callback, **request['geometric'])
        if not converged:
            raise RuntimeError('Geometry optimization did not converge; points preserved.')
        energy, gradient = surface(mol)
        if abs(gradient).max() > request['geometric']['convergence_gmax']:
            raise RuntimeError('Final geometry fails the specified maximum-gradient limit.')
        geom = dict(coordinates_bohr=mol.atom_coords().tolist(), energy_hartree=energy,
                    gradient=gradient.tolist(), converged=True)
        geom_file.write_text(json.dumps(geom, indent=2)+'\n')
    hessian_file = a.output/'hessian.npz'
    if hessian_file.exists():
        hessian = np.load(hessian_file)['hessian']
        antisymmetry = float(np.load(hessian_file)['antisymmetry'])
    elif a.kind == 'H20' and state == 0:
        surface(mol)
        # Reconstruct the native converged RKS object if the point was cached.
        if surface.mf is None:
            import hashlib
            key = hashlib.sha256(mol.atom_coords().astype('<f8').tobytes()).hexdigest()
            mf = dft.RKS(mol); mf.xc = H20; mf.grids.level = 4
            mf.__dict__.update(lib.chkfile.load(str(a.output/'points'/key/'h20.chk'), 'scf'))
            mf.converged = True; surface.mf = mf
        hessian = surface.mf.Hessian().kernel()
        matrix = hessian.transpose(0, 2, 1, 3).reshape(mol.natm*3, mol.natm*3)
        antisymmetry = float(abs(matrix-matrix.T).max())
        if antisymmetry > request['Hessian_antisymmetry_limit']:
            raise RuntimeError(f'Native Hessian antisymmetry {antisymmetry}; no frequency export.')
        np.savez(hessian_file, hessian=hessian, antisymmetry=antisymmetry)
    else:
        xyz = mol.atom_coords(); dim = xyz.size; h = .001
        columns = []
        surface(mol)
        central_branch = surface.last_info['coefficients']['chi'] == 1 if a.kind == 'MC' else None
        center = surface.reference
        for coordinate in range(dim):
            gradients = []
            for sign in [-1, 1]:
                coords = xyz.copy(); coords.ravel()[coordinate] += sign*h
                surface.reference = center
                _, g = surface(mol.set_geom_(coords, unit='Bohr', inplace=False))
                if a.kind == 'MC' and (surface.last_info['coefficients']['chi'] == 1) != central_branch:
                    raise RuntimeError('The Hessian stencil crosses the cap of the mixing law; no smooth curvature export.')
                gradients.append(g.ravel())
            columns.append((gradients[1]-gradients[0])/(2*h))
            np.savez(a.output/'hessian_progress.npz', columns=np.asarray(columns))
            print('HESSIAN_COLUMN', coordinate+1, dim, flush=True)
        raw = np.asarray(columns).T
        antisymmetry = float(abs(raw-raw.T).max())
        if antisymmetry > request['Hessian_antisymmetry_limit']:
            raise RuntimeError(f'Hessian antisymmetry {antisymmetry}; no frequency export.')
        matrix = (raw+raw.T)/2
        hessian = matrix.reshape(mol.natm, 3, mol.natm, 3).transpose(0, 2, 1, 3)
        np.savez(hessian_file, hessian=hessian, antisymmetry=antisymmetry, raw=raw)
    modes = thermo.harmonic_analysis(mol, hessian)
    freq = modes['freq_wavenumber']
    np.savez(a.output/'normal_modes.npz', **modes)
    # Keep imaginary modes explicit; a saddle is not relabelled as a minimum.
    report = dict(status='PASS', request=request, optimized=geom,
                  frequencies_cm_1_real=freq.real.tolist(),
                  frequencies_cm_1_imag=freq.imag.tolist(),
                  imaginary_mode_count=int(np.sum(abs(freq.imag) > 1)),
                  hessian_antisymmetry_hartree_per_bohr2=antisymmetry)
    (a.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print('SURFACE_COMPLETE', a.kind, a.state, report['imaginary_mode_count'], flush=True)


if __name__ == '__main__':
    main()
