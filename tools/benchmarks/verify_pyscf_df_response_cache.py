"""Frozen-reference qualification of exact cached DF response; remote only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np


def main():
    if platform.node() != 'oracle.sns.it':
        raise RuntimeError('Run response qualification on Oracle')
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--case', choices=('molecular', 'Ag', 'Au'), default='molecular')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--native-random-check', action='store_true')
    parser.add_argument('--compare-coulomb-cache',action='store_true')
    parser.add_argument('--compare-xc-cache',action='store_true')
    parser.add_argument('--automatic-grid',action='store_true')
    parser.add_argument('--assert-ao-restore',action='store_true')
    parser.add_argument('--output-label')
    args = parser.parse_args()
    from pyscf import dft, lib, scf
    from matrix_pyscf.tda_operator import prepare_tda_operator, restricted_tda_operator
    from matrix_pyscf.damped_response import PySCFIterativePolarizability
    if args.threads < 1:
        raise ValueError('Positive thread budget required')
    lib.num_threads(args.threads)
    root = args.campaign.resolve()
    molecular = args.case == 'molecular'
    source = root/'molecule/1-minus' if molecular else root/'complex'/args.case/'12-minus'
    checkpoint = source/'scf.chk'
    if not checkpoint.exists():
        raise RuntimeError('The completed SCF checkpoint is required; no new SCF is allowed')
    result_dir = root/('df-auto-qualification' if args.automatic_grid else 'df-xc-qualification' if args.compare_xc_cache else
                       'df-coulomb-qualification' if args.compare_coulomb_cache
                       else 'df-response-qualification')/args.case
    if args.output_label is not None:
        if Path(args.output_label).name!=args.output_label or args.output_label in ('.','..'):
            raise ValueError('A single output directory label is required')
        result_dir=root/args.output_label/args.case
    result_dir.mkdir(parents=True, exist_ok=True)
    mol = scf.chkfile.load_mol(str(checkpoint))
    mol.verbose = 4
    mol.output = str(result_dir/'electronic.log')
    mol.stdout = open(mol.output, 'a')
    mol.max_memory = 12000 if molecular else 60000
    values = scf.chkfile.load(str(checkpoint), 'scf')
    geometry = json.loads((source/'geometry.json').read_text())
    if np.max(abs(mol.atom_coords(unit='Angstrom')-geometry['coordinates_angstrom'])) > 1e-10:
        raise RuntimeError('The frozen checkpoint has another geometry')
    mf = dft.RKS(mol).density_fit()
    mf.xc = 'CAM-B3LYP'; mf.grids.level = 4; mf.small_rho_cutoff = 0
    mf.__dict__.update(values); mf.converged = True
    mf.grids.build(with_non0tab=True)
    fingerprints = {key:hashlib.sha256(np.ascontiguousarray(values[key]).tobytes()).hexdigest()
                    for key in ('mo_coeff','mo_occ','mo_energy','e_tot')}
    print('RESTORED_SCF_ZERO_CYCLES', args.case, flush=True)
    started = time.monotonic()
    baseline=None;reference_setup_seconds=None
    if args.assert_ao_restore:
        from pyscf.df.df import DF
        from matrix_numerics.native import CalibratedAction
        def forbidden(*args,**kwargs):raise RuntimeError('A qualified restart must reuse AO data and contraction choice')
        DF.build=forbidden;CalibratedAction.__init__=forbidden
        os.environ['MATRIX_PYSCF_AO_DF_CHECKPOINT']='1'
        os.environ['MATRIX_PYSCF_GRID_BACKEND']='auto'

    if args.compare_coulomb_cache or args.compare_xc_cache:
        os.environ['MATRIX_PYSCF_GRID_BACKEND']='manual'
    if args.compare_coulomb_cache or args.compare_xc_cache or args.automatic_grid:
        stamp=time.monotonic()
        if args.automatic_grid:os.environ['MATRIX_PYSCF_GRID_BACKEND']='native'
        if args.compare_coulomb_cache:os.environ['MATRIX_PYSCF_DF_COULOMB_CACHE']='0'
        if args.compare_xc_cache:os.environ['MATRIX_PYSCF_MO_XC_CACHE']='0'
        baseline=prepare_tda_operator(mf,df_exchange_cache=root/'df-exchange-cache').for_reference(mf)[0]
        reference_setup_seconds=time.monotonic()-stamp
        if args.automatic_grid:os.environ['MATRIX_PYSCF_GRID_BACKEND']='auto'
        if args.compare_coulomb_cache:os.environ['MATRIX_PYSCF_DF_COULOMB_CACHE']='1'
        if args.compare_xc_cache:os.environ['MATRIX_PYSCF_MO_XC_CACHE']='1'
    candidate_started=time.monotonic()
    prepared = prepare_tda_operator(mf, df_exchange_cache=root/'df-exchange-cache')
    candidate_setup_seconds=time.monotonic()-candidate_started
    setup_seconds = time.monotonic()-started
    fast, diagonal, dipoles, metadata = prepared.for_reference(mf)
    records = dict(host=platform.node(), case=args.case, scf_cycles=0,
                   scf_array_sha256=fingerprints, setup_seconds=setup_seconds,
                   n_excitations=len(diagonal), metadata=metadata,
                   reference_setup_seconds=reference_setup_seconds,candidate_setup_seconds=candidate_setup_seconds,
                   asserted_ao_restore=args.assert_ao_restore)
    print('EXACT_MO_CACHE_READY', args.case, len(diagonal), setup_seconds, flush=True)
    errors = []
    if not molecular:
        status = json.loads((source/'tda-ritz-checkpoint.json').read_text())
        if status['scf_array_sha256'] != fingerprints:
            raise RuntimeError('The saved native products belong to different orbitals')
        with np.load(source/'tda-ritz-checkpoint.npz') as data:
            stamp = time.monotonic(); actual = fast.batch(data['vectors'])
            seconds = time.monotonic()-stamp
            error = float(np.linalg.norm(actual-data['products'])/np.linalg.norm(data['products']))
        records['saved_native_products'] = dict(relative_error=error,seconds=seconds,vectors=3)
        errors.append(error)
        if baseline is not None:
            timings=[]
            with np.load(source/'tda-ritz-checkpoint.npz') as data:
                for name,action in (('reference',baseline),('optimized',fast),('reference',baseline)):
                    stamp=time.monotonic();value=action.batch(data['vectors'])
                    timings.append(dict(backend=name,seconds=time.monotonic()-stamp))
                    errors.append(float(np.linalg.norm(value-data['products'])/np.linalg.norm(data['products'])))
            records['matched_action_timings']=timings
            records['compared_contraction']=('automatic J/XC' if args.automatic_grid else 'Coulomb+XC' if args.compare_xc_cache and args.compare_coulomb_cache
                else 'XC' if args.compare_xc_cache else 'Coulomb')
            records['matched_action_speed_ratio']=min(timings[0]['seconds'],timings[2]['seconds'])/timings[1]['seconds']
        print('PRESERVED_NATIVE_ACTION_ERROR', error, seconds, flush=True)
    if args.assert_ao_restore and (source/'response-components.json').exists():
        from matrix_pyscf.damped_response import HARTREE_NM
        certificate=json.loads((source/'response-components.json').read_text())
        archive=source/'response-components.npz'
        optical=json.loads((root/'reference.json').read_text())
        if (certificate['laser_nm']!=optical['laser_nm']
                or certificate['damping_hartree']!=optical['damping_hartree']
                or certificate['scf_array_sha256']!=fingerprints
                or certificate['archive_sha256']!=hashlib.sha256(archive.read_bytes()).hexdigest()
                or len(certificate['diagnostics'])!=6
                or max(c['relative_residual'] for c in certificate['diagnostics'])>1e-9):
            raise RuntimeError('The preserved six-response certificate differs')
        with np.load(archive) as data:solutions=np.asarray(data['response_vectors'])
        if solutions.shape!=(2,3,len(diagonal)):raise RuntimeError('Incomplete preserved response vectors')
        stamp=time.monotonic();products=fast.batch(solutions.reshape(6,-1)).reshape(solutions.shape)
        z=HARTREE_NM/certificate['laser_nm']+1j*certificate['damping_hartree']
        residuals=[]
        for branch,sign in enumerate((-1,1)):
            for axis in range(3):
                residual=products[branch,axis]+sign*z*solutions[branch,axis]-dipoles[axis]
                residuals.append(float(np.linalg.norm(residual)/(np.linalg.norm(dipoles[axis]) or 1.)))
        records['preserved_six_equations']=dict(cached_original_residuals=residuals,
            maximum_prior_native_residual=max(c['relative_residual'] for c in certificate['diagnostics']),
            seconds=time.monotonic()-stamp,new_linear_solves=0)
        if max(residuals)>1e-9:raise RuntimeError('The restored operator does not reproduce the six original equations')
    if molecular or args.native_random_check or args.compare_coulomb_cache or args.compare_xc_cache or args.automatic_grid:
        native, _, _, _ = restricted_tda_operator(mf)
        vector = np.random.default_rng(625).normal(size=len(diagonal))
        vector = vector + 1j*np.random.default_rng(626).normal(size=len(diagonal))
        vector /= np.linalg.norm(vector)
        stamp=time.monotonic(); expected=native(vector); native_seconds=time.monotonic()-stamp
        stamp=time.monotonic(); actual=fast(vector); fast_seconds=time.monotonic()-stamp
        error=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
        errors.append(error)
        records['complex_action'] = dict(relative_error=error,native_seconds=native_seconds,
                                         cached_seconds=fast_seconds,
                                         speed_ratio=native_seconds/fast_seconds)
        print('FULL_COMPLEX_ACTION_ERROR',error,native_seconds,fast_seconds,flush=True)
    if molecular:
        reference=json.loads((root/'molecule-native-df/1-minus/response.json').read_text())
        alpha=np.asarray(reference['tensor_au']);alpha=alpha[...,0]+1j*alpha[...,1]
        provider=PySCFIterativePolarizability(mf,tolerance=1e-9,prepared_operator=prepared)
        stamp=time.monotonic()
        actual=provider.tensor(laser_nm=514.5,damping_hartree=.0037)
        error=float(np.linalg.norm(actual-alpha)/np.linalg.norm(alpha))
        records['polarizability']=dict(relative_error=error,seconds=time.monotonic()-stamp,
            diagnostics=provider.diagnostics,tensor_au=np.stack((actual.real,actual.imag),axis=-1).tolist())
        errors.append(error)
        print('COMPLETE_TENSOR_ERROR',error,flush=True)
    action_limit=1e-10 if args.compare_coulomb_cache or args.compare_xc_cache or args.automatic_grid or args.assert_ao_restore else 1e-8
    if hasattr(fast,'contraction_metadata'):records['metadata'].update(fast.contraction_metadata())
    if args.assert_ao_restore and not records['metadata']['grid_backend_selection']['reused_calibration']:
        raise RuntimeError('The restart did not reuse its qualified contraction choice')
    records['action_qualification_tolerance']=action_limit
    records['passed']=bool(max(errors)<action_limit)
    path=result_dir/'results.json'
    temporary=path.with_suffix('.json.tmp');temporary.write_text(json.dumps(records,indent=2)+'\n');temporary.replace(path)
    print(json.dumps(records,indent=2),flush=True)
    if not records['passed']:
        raise RuntimeError('The optimized representation differs from the native operator')


if __name__ == '__main__':
    main()
