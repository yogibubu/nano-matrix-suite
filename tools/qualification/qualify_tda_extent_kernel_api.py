#!/usr/bin/env python3
"""Validate the production optional K filter against archived prototype solves."""
from dataclasses import replace
from pathlib import Path
import json,hashlib,platform
import qualify_tda_extent_correction as source
from matrix_gfn2 import ImportedTDAOperator, OhnoTDAParameters, ProjectedTDAVirtualSpace
from matrix_gfn2.tda_extent_correction import _virtual_extent_filter
from matrix_gfn2.tda_virtual_space import _reference_fingerprint
q,np=source.q,source.np
OUT=q.ROOT/'docs/reports/tda_extent_kernel_20261022'


def main():
    q.lib.num_threads(8);protocol=json.loads((OUT/'protocol.json').read_text());checks={}
    for system in protocol['systems']:
        old,ref,original=source.load(system);folder=OUT/system;record=json.loads((folder/'result.json').read_text());cases=[]
        for trial in record['trials']:
            beta=trial['beta'];parameters=OhnoTDAParameters.from_ground_state_exchange(.25,extent_exchange_damping=beta)
            op=ImportedTDAOperator(ref,parameters=parameters,selection=original.selection)
            saved=np.load(folder/f'beta_{beta:g}.npz');vectors=saved['amplitudes'].T;energy=saved['energies_hartree']
            residual=np.linalg.norm(op.apply_block(vectors)-vectors*energy,axis=0)
            ferr=0. if beta==0 else float(np.max(np.abs(op.virtual_extent_filter-saved['filter'])))
            positions=np.unique(np.linspace(0,op.dimension-1,12,dtype=int));unit=np.zeros((op.dimension,len(positions)));unit[positions,np.arange(len(positions))]=1
            diag_error=float(np.max(np.abs(op.apply_block(unit)[positions,np.arange(len(positions))]-op.diagonal_hartree[positions])))
            if max(residual)>1e-9 or ferr>1e-9 or diag_error>1e-10:raise RuntimeError('Production filter differs from prototype')
            cases.append(dict(beta=beta,max_residual_hartree=float(max(residual)),filter_max_difference=ferr,diagonal_max_error_hartree=diag_error))
        bare=replace(ref,radial_second_moment_ao=None)
        zero=ImportedTDAOperator(bare,parameters=OhnoTDAParameters(.225,extent_exchange_damping=0),selection=original.selection)
        old_op=ImportedTDAOperator(bare,parameters=OhnoTDAParameters(.225,extent_exchange_damping=0),selection=original.selection)
        block=original.amplitudes[:2].T
        if not np.array_equal(zero.apply_block(block),old_op.apply_block(block)):raise RuntimeError('Zero filter changes original operator')
        try:ImportedTDAOperator(bare,parameters=OhnoTDAParameters(.225,extent_exchange_damping=.5),selection=original.selection)
        except ValueError:pass
        else:raise RuntimeError('Missing r^2 did not reject a positive filter')
        checks[system]=dict(trials=cases,zero_without_moments_identical=True,positive_filter_requires_moments=True)
        if system=='imidazole':
            params=OhnoTDAParameters(.225,extent_exchange_damping=.5)
            op=ImportedTDAOperator(ref,parameters=params,selection=original.selection)
            no,nv=op.shape;rotation=np.linalg.qr(np.random.default_rng(43).normal(size=(nv,nv)))[0];vi=original.retained_virtual_orbitals
            space=ProjectedTDAVirtualSpace(_reference_fingerprint(ref),vi,rotation,rotation.T@(ref.orbital_energies_hartree[vi,None]*rotation),np.ones(nv),nv,nv,np.array([],dtype=int),None)
            projected=ImportedTDAOperator(ref,parameters=params,virtual_space=space)
            x=original.amplitudes[:4].T
            rotated=(x.reshape(no,nv,-1).transpose(2,0,1)@rotation).reshape(4,-1).T
            expected=(op.apply_block(x).reshape(no,nv,-1).transpose(2,0,1)@rotation).reshape(4,-1).T
            covariance=float(np.max(np.abs(projected.apply_block(rotated)-expected)))
            if covariance>1e-9:raise RuntimeError('Projected filter is not covariant')
            delta=np.array([1.3,-2.1,.7]);shifted=replace(ref,coordinates_bohr=ref.coordinates_bohr-delta,
                dipole_ao=ref.dipole_ao+delta[:,None,None]*ref.overlap,
                radial_second_moment_ao=ref.radial_second_moment_ao+2*np.einsum('d,dmn->mn',delta,ref.dipole_ao)+(delta@delta)*ref.overlap)
            shift=ImportedTDAOperator(shifted,parameters=params,selection=original.selection)
            translation=float(np.max(np.abs(shift.apply_block(x)-op.apply_block(x))))
            oo=ref.coefficients[:,op.occupied];vv=op.virtual_coefficients
            ortho=np.linalg.qr(np.random.default_rng(29).normal(size=(no,no)))[0]
            F,_=_virtual_extent_filter(ref,oo@ortho,vv,.5)
            occ_error=float(np.max(np.abs(F-op.virtual_extent_filter)))
            if translation>1e-9 or occ_error>1e-9:raise RuntimeError('Filter reference invariance failed')
            checks[system].update(projected_covariance_error_hartree=covariance,translation_operator_error_hartree=translation,occupied_rotation_filter_error=occ_error)
    payload=dict(complete=True,checks=checks,source_sha256={str(p.relative_to(q.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),q.ROOT/'packages/matrix-gfn2/src/matrix_gfn2/imported_tda.py',q.ROOT/'packages/matrix-gfn2/src/matrix_gfn2/tda_extent_correction.py']})
    q.write_json(OUT/'api_validation.json',payload);print(json.dumps(payload,indent=2))

if __name__=='__main__':
    if not platform.node().startswith('oracle'):raise SystemExit('Run on Oracle')
    main()
