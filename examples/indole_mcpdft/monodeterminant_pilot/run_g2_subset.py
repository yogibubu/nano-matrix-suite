"""Fixed-parameter monodeterminant pilot: original PBE0 vs two 20% variants.

Seven predeclared equilibrium molecules, five atomic fragments, jun-cc-pVTZ.
Only Oracle/Mac Studio may execute electronic work; this driver guards Mac.
No fitting, geometry optimization or new spectroscopic calculation.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import platform
import subprocess

import ase
from ase import Atoms
from ase.data import g2, g2_1, g2_2
import numpy as np
import pyscf
from pyscf import dft, gto, lib
from pyscf.gto.basis import parse_gaussian

from spin_pbe_scf import make_eval_xc, verify_derivatives

MOLECULES = ('H2','H2O','NH3','CH4','HF','CO','N2')
ATOMS = ('H','C','N','O','F')
MODELS = {
    'PBE0': dict(exchange=.25,parallel=1.,antiparallel=1.,native='PBE0'),
    'PBE20_C100': dict(exchange=.2,parallel=1.,antiparallel=1.,native='0.2*HF+0.8*GGA_X_PBE,GGA_C_PBE'),
    'PBE20_C80SS_100OS': dict(exchange=.2,parallel=.8,antiparallel=1.,native=None),
}
HA_KCAL = 627.5094740631


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('basis',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--basis-label',choices=['jun-cc-pVTZ','3F12-','3F12-extended'],default='jun-cc-pVTZ')
    args = p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    basis_manifest=None
    basis_loader_sha256=None
    if args.basis_label=='jun-cc-pVTZ':
        assert args.basis.name.lower()=='jun-cc-pvtz.gbs'
        basis = {e:parse_gaussian.load(str(args.basis),e) for e in ATOMS}
    elif args.basis_label=='3F12-':
        import packaged_3f12
        all_basis=packaged_3f12.load_basis(args.basis)
        basis={e:all_basis[e] for e in ATOMS}
        basis_manifest=packaged_3f12.verify_basis(args.basis,ATOMS)
        basis_loader_sha256=sha(packaged_3f12.__file__)
    else:
        import extended_3f12
        basis,basis_manifest=extended_3f12.load_and_verify(args.basis,ATOMS)
        basis_loader_sha256=sha(extended_3f12.__file__)
    records = {name:g2.data[name] for name in ATOMS+MOLECULES}
    request = dict(driver_sha256=sha(Path(__file__)),functional_sha256=sha(Path(__file__).with_name('spin_pbe_scf.py')),
                   basis=args.basis_label,basis_sha256=sha(args.basis),basis_manifest=basis_manifest,
                   basis_loader_sha256=basis_loader_sha256,molecules=list(MOLECULES),atomic_fragments=list(ATOMS),
                   models=MODELS,grids_level=4,scf_conv_tol=1e-10,max_scf_cycles=100,
                   pyscf_version=pyscf.__version__,ase_version=ase.__version__,
                   ASE_G2_1_source_sha256=sha(inspect.getsourcefile(g2_1)),
                   ASE_G2_2_source_sha256=sha(inspect.getsourcefile(g2_2)),
                   geometry_and_thermochemistry_records=records,
                   geometry_source='ASE G2 database; fixed MP2(full)/6-31G(d) geometries',
                   reference_source='ASE G2 thermochemical electronic atomization extrapolations in kcal/mol',
                   geometry_optimization=False,parameter_fitting=False,
                   user_definition='Original PBE0 with full correlation; 20% exchange with either full PBE correlation or 80% parallel and 100% antiparallel PBE correlation in the Stoll convention.')
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'request.json').exists():
        assert json.loads((args.output/'request.json').read_text())==request
    else:
        (args.output/'request.json').write_text(json.dumps(request,indent=2))

    def run_point(name, model_name, parameters, seed=None, custom=False):
        folder = args.output/name/model_name
        folder.mkdir(parents=True,exist_ok=True)
        # Isolate a failed point without relaxing its numerical qualification
        # or rerunning the same failed SCF indefinitely. Independent species
        # remain evaluable; incomplete atomizations are reported as missing.
        failure_file = folder/'unconverged.json'
        prior_log = folder/'native.log'
        if failure_file.exists():
            return None,None
        if not (folder/'result.json').exists() and prior_log.exists() and 'SCF not converged.' in prior_log.read_text():
            failure_file.write_text(json.dumps(dict(name=name,model=model_name,
                status='Unconverged checkpoint retained; not admitted to atomization statistics',
                log_sha256=sha(prior_log)),indent=2))
            return None,None
        record = records[name]
        atoms = Atoms(record['symbols'],positions=record['positions'])
        spin = int(round(sum(record.get('magmoms') or [])))
        mol = gto.M(atom=list(zip(atoms.get_chemical_symbols(),atoms.positions.tolist())),unit='Angstrom',
                    basis={e:basis[e] for e in set(atoms.get_chemical_symbols())},charge=0,spin=spin,
                    max_memory=16000,verbose=4,output=str(folder/'native.log'))
        mf = dft.UKS(mol) if spin else dft.RKS(mol)
        mf.grids.level = 4
        mf.conv_tol = 1e-10
        mf.max_cycle = 100
        mf.chkfile = str(folder/'scf.chk')
        if custom or parameters['native'] is None:
            # PySCF get_veff also checks libxc.is_hybrid_xc(mf.xc). The
            # callable's hybrid_coeff hook alone does not activate exact K.
            mf.xc = 'HF'
            mf.define_xc_(make_eval_xc(parameters['exchange'],parameters['parallel'],parameters['antiparallel']),
                          xctype='GGA',hyb=parameters['exchange'])
        else:
            mf.xc = parameters['native']
        np.testing.assert_allclose(mf._numint.rsh_and_hybrid_coeff(mf.xc,spin=spin)[2],parameters['exchange'],rtol=0,atol=1e-12)
        assert mf._numint.libxc.is_hybrid_xc(mf.xc)
        result_file = folder/'result.json'
        if result_file.exists():
            result = json.loads(result_file.read_text())
            assert result['converged']
            assert result['parameters']==parameters and result['custom']==custom
            mf.__dict__.update(lib.chkfile.load(mf.chkfile,'scf'))
            mf.converged = True
            return result,mf.make_rdm1()
        if Path(mf.chkfile).exists():
            checkpoint = lib.chkfile.load(mf.chkfile,'scf')
            if checkpoint and 'mo_coeff' in checkpoint and 'mo_occ' in checkpoint:
                mf.__dict__.update(checkpoint)
                seed = mf.make_rdm1()
        energy = mf.kernel(dm0=seed)
        if not mf.converged:
            failure_file.write_text(json.dumps(dict(name=name,model=model_name,
                status='Unconverged checkpoint retained; not admitted to atomization statistics',
                last_energy_hartree=float(energy)),indent=2))
            print('SCF unqualified',name,model_name,flush=True)
            return None,None
        dm = mf.make_rdm1()
        overlap = mf.get_ovlp()
        electron_count = float(np.einsum('ij,ji->',dm.sum(axis=0) if spin else dm,overlap))
        np.testing.assert_allclose(electron_count,mol.nelectron,rtol=0,atol=1e-7)
        fock = mf.get_fock(dm=dm)
        if spin:
            residual = max(np.linalg.norm(f@d@overlap-overlap@d@f) for f,d in zip(fock,dm))
            ss = float(mf.spin_square()[0])
        else:
            residual = np.linalg.norm(fock@dm@overlap-overlap@dm@fock)
            ss = 0.
        assert residual<1e-4, f'Fock commutator residual too large: {residual}'
        result = dict(name=name,model=model_name,parameters=parameters,custom=custom,
                      energy_hartree=float(energy),converged=bool(mf.converged),
                      electrons=electron_count,spin_2Ms=spin,spin_square=ss,
                      fock_commutator_norm=float(residual),basis_functions=mol.nao_nr(),
                      checkpoint_sha256=sha(mf.chkfile))
        result_file.write_text(json.dumps(result,indent=2))
        print('SCF complete',name,model_name,energy,flush=True)
        return result,dm

    verification_file = args.output/'verification.json'
    if verification_file.exists():
        verification = json.loads(verification_file.read_text())
    else:
        verification = verify_derivatives()
        scf_comparisons = []
        for name in ['H2O','C']:
            native,dm = run_point(name,'PBE0',MODELS['PBE0'])
            repeated,custom_dm = run_point(name,'custom_PBE0_verification',MODELS['PBE0'],seed=dm,custom=True)
            error = abs(native['energy_hartree']-repeated['energy_hartree'])
            np.testing.assert_allclose(native['energy_hartree'],repeated['energy_hartree'],rtol=0,atol=1e-8)
            np.testing.assert_allclose(dm,custom_dm,rtol=0,atol=2e-5)
            scf_comparisons.append(dict(name=name,energy_error_hartree=error,max_dm_error=float(np.max(abs(dm-custom_dm)))))
        verification.update(native_custom_PBE0_scf_checks=scf_comparisons,
                            driver_sha256=request['driver_sha256'],functional_sha256=request['functional_sha256'])
        verification_file.write_text(json.dumps(verification,indent=2))
    assert verification['functional_sha256']==request['functional_sha256']
    results = {model:{} for model in MODELS}
    for name in ATOMS+MOLECULES:
        native,dm = run_point(name,'PBE0',MODELS['PBE0'])
        results['PBE0'][name] = native
        for model in [m for m in MODELS if m!='PBE0']:
            result,_ = run_point(name,model,MODELS[model],seed=dm)
            results[model][name] = result
    rows = []
    for name in MOLECULES:
        atoms = Atoms(records[name]['symbols'])
        # ASE's imported helper closes over g2_1.data and misses H2 from
        # g2_2. Apply its published thermochemical formula to the combined
        # frozen records instead, retaining the same electronic reference.
        record = records[name]
        reference = -record['enthalpy']+record['ZPE']+record['thermal correction']
        reference += sum(records[e]['enthalpy']-records[e]['thermal correction']
                         for e in atoms.get_chemical_symbols())
        if name in g2_1.data:
            np.testing.assert_allclose(reference,g2.get_atomization_energy(name),rtol=0,atol=1e-10)
        row = dict(molecule=name,reference_atomization_kcal_mol=reference)
        for model in MODELS:
            fragments = atoms.get_chemical_symbols()
            if results[model][name] is None or any(results[model][e] is None for e in fragments):
                row[model] = None
                continue
            atomic_energy = sum(results[model][element]['energy_hartree'] for element in atoms.get_chemical_symbols())
            atomization = (atomic_energy-results[model][name]['energy_hartree'])*HA_KCAL
            row[model] = dict(atomization_kcal_mol=atomization,error_kcal_mol=atomization-reference)
        rows.append(row)
    stats = {}
    common = [r for r in rows if all(r[m] is not None for m in MODELS)]
    for model in MODELS:
        errors = np.array([r[model]['error_kcal_mol'] for r in common])
        stats[model] = dict(MAE_kcal_mol=float(np.mean(abs(errors))),RMSE_kcal_mol=float(np.sqrt(np.mean(errors**2))),
                            mean_signed_error_kcal_mol=float(np.mean(errors)),max_absolute_error_kcal_mol=float(np.max(abs(errors))))
    report = dict(request=request,host=platform.node(),threads=lib.num_threads(),verification=verification,
                  scf_results=results,atomization_rows=rows,statistics=stats,
                  statistics_common_molecules=[r['molecule'] for r in common],
                  planned_molecules=list(MOLECULES),
                  limitation='Small predeclared equilibrium subset, fixed MP2 geometries, one diffuse triple-zeta basis. All-electron nonrelativistic SCF, no new geometry/ZPE/SO corrections. Atomic fragments use UKS highest-spin states. No orbital-stability or response-kernel qualification; Stoll partition is a model convention, not an exact spin AC decomposition. No parameters fitted to these data.')
    (args.output/'result.json').write_text(json.dumps(report,indent=2))
    print('MONODETERMINANT PILOT COMPLETE',json.dumps(stats),flush=True)


if __name__=='__main__':
    main()
