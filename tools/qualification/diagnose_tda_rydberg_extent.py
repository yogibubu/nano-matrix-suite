#!/usr/bin/env python3
"""Oracle-only diagnosis of diffuse-particle compression in imported Ohno K.

No backend two-electron integral or response kernel is evaluated. Compare the
atom-population K with one-electron potentials of unit model atom charges:
point charges and normalized Gaussian charges with alpha_A=pi*eta_A**2/2.
Two identical such Gaussian charges have onsite Coulomb interaction eta_A.
These are uncalibrated diagnostic response models, not production defaults.
"""
import argparse,json,os,platform
from pathlib import Path
import qualify_tda_jk_references as r
from matrix_gfn2 import ImportedTDAOperator
from matrix_gfn2.sf_tda import grimme_stda_atomic_hardnesses
from scipy.sparse.linalg import LinearOperator,eigsh

q,np=r.q,r.np
OUT=q.ROOT/'docs/reports/tda_rydberg_diagnosis_20261022'
SOURCES={'pyridine':Path('/example/compute-workspace/MATRIX-runs/tda-pyridine-pyrrole-20261022-v1/docs/reports/tda_pyridine_pyrrole_20261022'),
         'pyrrole':Path('/example/compute-workspace/MATRIX-runs/tda-pyridine-pyrrole-20261022-v1/docs/reports/tda_pyridine_pyrrole_20261022'),
         'imidazole':Path('/example/compute-workspace/MATRIX-runs/tda-frozen-validation-20261022-v1/docs/reports/tda_frozen_validation_20261022'),
         'cytosine':Path('/example/compute-workspace/MATRIX-runs/tda-frozen-validation-20261022-v1/docs/reports/tda_frozen_validation_20261022'),
         'thymine':Path('/example/compute-workspace/MATRIX-runs/tda-frozen-validation-20261022-v1/docs/reports/tda_frozen_validation_20261022'),
         'uracil':Path('/example/compute-workspace/MATRIX-runs/tda-uracil-application-20261022-v1/docs/reports/tda_uracil_application_20261022')}

def calculate(system,solve=False):
    q.lib.num_threads(8);folder=SOURCES[system]/('results/pbe0_avtz' if system=='uracil' else system+'/results/pbe0_avtz')
    data=json.loads((folder/'result.json').read_text());ref=q.ImportedTDAReference.from_npz(folder/'reference.npz')
    spectra=np.load(folder/'selected_full.npz');x=spectra['amplitudes'];energies=spectra['energies_hartree']
    dest=OUT/system;dest.mkdir(parents=True,exist_ok=True)
    def stage(s):q.write_json(dest/'status.json',dict(stage=s,pid=os.getpid()))
    stage('one-electron model potentials')
    mol=q.gto.M(atom=[(int(z),xyz) for z,xyz in zip(ref.atomic_numbers,ref.coordinates_bohr)],basis=data['basis'],cart=True,unit='Bohr',verbose=0)
    parameters=q.OhnoTDAParameters.from_ground_state_exchange(data['ground_exchange'], extent_exchange_damping=0)
    op=ImportedTDAOperator(ref,parameters=parameters,selection=q.ImportedTDASelection(data['full_window_ev']))
    no,nv=op.shape;cv=ref.coefficients[:,no:];eta=grimme_stda_atomic_hardnesses()[ref.atomic_numbers-1]
    potentials={kind:[] for kind in ('point','gaussian')}
    for atom,position in enumerate(ref.coordinates_bohr):
        for kind in potentials:
            alpha=0. if kind=='point' else np.pi*eta[atom]**2/2
            with mol.with_rinv_origin(position),mol.with_rinv_zeta(alpha):v=mol.intor('int1e_rinv')
            potentials[kind].append(cv.T@v@cv)
    potentials={k:np.array(v) for k,v in potentials.items()}
    np.savez_compressed(dest/'model_potential_virtual_matrices.npz',**potentials,eta=eta,gaussian_alpha=np.pi*eta**2/2)
    gap=np.einsum('ri,i,ri->r',x,op._gaps,x)
    z=x@op._qov.T;j=2*np.einsum('rA,AB,rB->r',z,op.coulomb_interaction_hartree,z)
    original_screened=op._screened_qvv
    # Contract K independently and reconstruct the existing response energy.
    def k_apply(screened,vectors):
        b=vectors.T;amplitudes=b.reshape(no,nv,-1);out=np.zeros_like(amplitudes)
        for oo,v in zip(op._qoo,screened):
            left=(oo@b.reshape(no,-1)).reshape(amplitudes.shape)
            out+=np.einsum('ibk,bc->ick',left,v,optimize=True)
        return out.reshape(b.shape).T
    k0=np.einsum('ri,ri->r',x,k_apply(original_screened,x))
    reconstruction=gap+j-parameters.exact_exchange*k0
    error=float(np.max(np.abs(reconstruction-energies))*q.EV)
    if error>1e-7:raise RuntimeError(f'Energy decomposition failed: {error} eV')
    record=dict(system=system,basis=data['basis'],response_exchange=parameters.exact_exchange,
        no_backend_two_electron_integrals=True,production_changed=False,reconstruction_max_error_ev=error,
        original_energies_ev=(energies*q.EV).tolist(),gap_ev=(gap*q.EV).tolist(),coulomb_2j_ev=(j*q.EV).tolist(),
        original_exchange_binding_ev=(parameters.exact_exchange*k0*q.EV).tolist(),assignments=data['assignments'],
        descriptors=data['descriptors'],models={},formula='K_ia,jb=sum_A q_A^ij <a|v_A|b>; v_A=erf(sqrt(alpha_A)*|r-R_A|)/|r-R_A|; alpha_A=pi*eta_A^2/2. Point limit alpha=0 in PySCF API. Original Ohno J and a_response=.225 unchanged.')
    for kind,screened in potentials.items():
        stage(kind+' fixed-vector expectation')
        k=np.einsum('ri,ri->r',x,k_apply(screened,x));correction=parameters.exact_exchange*(k0-k)*q.EV
        branch=dict(exchange_binding_ev=(parameters.exact_exchange*k*q.EV).tolist(),first_order_correction_ev=correction.tolist(),
            fixed_vector_rayleigh_ev=(reconstruction*q.EV+correction).tolist(),rediagonalized=False)
        if solve:
            stage(kind+' full-space rediagonalization');op._screened_qvv=screened
            linear=LinearOperator((op.dimension,op.dimension),matvec=op.apply,matmat=op.apply_block,dtype=float)
            values,vectors=eigsh(linear,k=24,which='SA',ncv=128,tol=1e-10,maxiter=2000,v0=np.random.default_rng(0).standard_normal(op.dimension))
            order=values.argsort();values=values[order];vectors=vectors[:,order]
            residual=np.linalg.norm(op.apply_block(vectors)-vectors*values,axis=0)
            if max(residual)>1e-9:raise RuntimeError('Diagnostic response unconverged')
            branch.update(rediagonalized=True,roots_ev=(values*q.EV).tolist(),max_residual_hartree=float(max(residual)),
                matched_to_original=q.assignment(vectors.T,x,values*q.EV,energies*q.EV))
            np.savez_compressed(dest/(kind+'_full.npz'),amplitudes=vectors.T,energies_hartree=values,residuals_hartree=residual)
        record['models'][kind]=branch;q.write_json(dest/'partial.json',record)
    q.write_json(dest/'result.json',record);stage('complete')

if __name__=='__main__':
    if not platform.node().startswith('oracle'):raise SystemExit('Run on Oracle')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--system',choices=SOURCES,required=True);parser.add_argument('--solve',action='store_true');args=parser.parse_args();calculate(args.system,args.solve)
