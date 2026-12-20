"""KEYMAKER: frozen TRINITY moments -> coupled LOCK thermal absorption.

This owner consumes acquired fields only. No electronic job, empirical
population substitution, or implicit refit belongs to this workflow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
from scipy.constants import Boltzmann, c, epsilon_0, h, hbar

from .contracted_rovib import (ContractedRovibModel, solve_contracted_rovib,
                              write_contracted_rovib_model)
from .native_rotor import dipole_transition_matrix

BUNDLE_SCHEMA = 'matrix.trinity.lock_thermal_bundle.v1'
REQUEST_SCHEMA = 'matrix.keymaker.thermal_rovibrational_request.v1'
RESULT_SCHEMA = 'matrix.lock.thermal_rovibrational_result.v1'
PROTOCOL_ID = 'trinity-lock-thermal-absorption.v1'
CM_TO_MHZ = 29979.2458
K_CM_K = Boltzmann / (h*c*100)
DEBYE_SI = 3.33564e-30
A_CM_DEBYE = (2*np.pi*100)**3*DEBYE_SI**2/(3*np.pi*epsilon_0*hbar)


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _hermitian(value, shape, name):
    array = np.asarray(value, complex)
    if (array.shape != shape or not np.all(np.isfinite(array))
            or not np.allclose(array, array.conj().swapaxes(-1,-2), rtol=1e-11, atol=1e-12)):
        raise ValueError(f'{name} must be finite Hermitian matrices of shape {shape}')
    return array


def prepare_trinity_thermal_bundle(gvpt2, rovibrational, moments_debye, outdir, *,
        coordinate_id, field_sha256, spin_weights_K_parity, moment_basis,
        coriolis_treatment, diabatic_rotational_constants_cm=None,
        coriolis_matrices_cm=None, symmetries=None, distortion=None):
    """Transport both moment endpoints into the same LOCK diabatic basis.

    Explicit Coriolis requires producer-supplied deperturbed rotational
    constants. Passing alpha constants and explicit Coriolis together is
    forbidden, since that counts their second-order contribution twice.
    The producer must supply the complete dipole matrix on the retained
    space, including mixed-group elements; missing entries are not inferred.
    """
    from .lock_contracted import build_lock_contracted_model
    from matrix_trinity.spectroscopic_inference import assigned_columns
    n = len(gvpt2.states)
    moments = _hermitian(moments_debye, (3,n,n), 'transition dipoles')
    if moment_basis == 'assigned_eigenstates':
        U = assigned_columns(gvpt2)
        moments = U[None,:,:] @ moments @ U.conj().T[None,:,:]
    elif moment_basis != 'diabatic_products':
        raise ValueError('declare assigned_eigenstates or diabatic_products moment basis')
    if coriolis_treatment == 'explicit':
        if diabatic_rotational_constants_cm is None or coriolis_matrices_cm is None:
            raise ValueError('explicit Coriolis requires matched diabatic constants and matrices')
    elif coriolis_treatment == 'vpt2_alpha':
        if diabatic_rotational_constants_cm is not None or coriolis_matrices_cm is not None:
            raise ValueError('alpha and explicit Coriolis cannot be combined')
    else:
        raise ValueError('declare explicit or vpt2_alpha Coriolis treatment')
    weights = np.asarray(spin_weights_K_parity, float)
    if weights.shape != (n,2) or np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError('finite nonnegative spin weights for every vibrational state and K parity required')
    if not coordinate_id or not field_sha256 or any(not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v) for v in field_sha256.values()):
        raise ValueError('coordinate identity and source field SHA256 hashes required')
    model = build_lock_contracted_model(gvpt2, rovibrational, symmetries=symmetries,
        distortion=distortion, diabatic_rotational_constants_cm=diabatic_rotational_constants_cm,
        coriolis_matrices_cm=coriolis_matrices_cm)
    out = Path(outdir); out.mkdir(parents=True,exist_ok=True)
    write_contracted_rovib_model(out/'model.json',model)
    np.savez_compressed(out/'moments.npz', moments_debye=moments, spin_weights_K_parity=weights)
    manifest = dict(schema=BUNDLE_SCHEMA, coordinate_id=coordinate_id,
        field_sha256=dict(field_sha256), coriolis_treatment=coriolis_treatment,
        moment_basis='diabatic_products', moment_input_basis=moment_basis,
        model='model.json', moments='moments.npz',
        sha256={name:_digest(out/name) for name in ('model.json','moments.npz')},
        completeness='producer-declared retained vibrational space; thermal convergence requires domain expansion',
        electronic_acquisition=False)
    (out/'bundle.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return out/'bundle.json'


def prepare_automatic_trinity_thermal_bundle(gvpt2, rovibrational, cubic_cm,
        moments_debye, outdir, **metadata):
    """Default general model: keep all acquired linear-metric Coriolis terms.

    Direct metric curvature and cubic-force shifts define diabatic rotors.
    Virtual Coriolis contributions are generated only by LOCK, so no
    frequency-denominator threshold or molecule-specific correction is needed.
    Users can instead call the explicit producer for a documented partial
    interacting manifold or the perturbative-alpha control.
    """
    from matrix_trinity.contracted_coriolis import contract_modal_coriolis
    w=np.asarray(rovibrational.mode_frequencies_cm,float)
    f3=np.asarray(cubic_cm,float);n=len(w)
    g1=np.asarray(rovibrational.metric_first_cm,float)
    g2=np.asarray(rovibrational.metric_second_diagonal_cm,float)
    if (w.shape!=(len(gvpt2.frequencies_cm),) or np.any(w<=0)
            or f3.shape!=(n,n,n) or g1.shape!=(n+3,n+3,n) or g2.shape!=g1.shape):
        raise ValueError('complete matched nonlinear stable modal force/metric tensors required')
    direct=np.zeros((n,3))
    for i in range(n):
        for axis in range(3):
            r=n+axis
            direct[i,axis]=-g2[r,r,i]/4
            for j in range(n):
                rho=f3[j,i,i]+g1[i,i,j]
                direct[i,axis]+=rho*g1[r,r,j]/(4*w[j])
    components=np.asarray(rovibrational.delta_components_cm)
    if components.shape!=(n,3,3):raise ValueError('resolved curvature, virtual and cubic rotation corrections required')
    vacuum=np.asarray(rovibrational.equilibrium_b_cm)+components[:,:,(0,2)].sum(axis=(0,2))
    diabatic=vacuum-np.asarray(gvpt2.states)@direct
    C=contract_modal_coriolis(gvpt2.states,g1)
    path=prepare_trinity_thermal_bundle(gvpt2,rovibrational,moments_debye,outdir,
        coriolis_treatment='explicit',diabatic_rotational_constants_cm=diabatic,
        coriolis_matrices_cm=C,**metadata)
    return path


def plan_thermal_rovibrational_request(bundle, outdir, *, temperature_K,
        allowed_compute_hosts, memory_budget_bytes, comparisons=(),
        j_max=None, rotational_tail_target=1e-6, maximum_j=100):
    """Make inspectable, editable defaults from explicit molecular artifacts.

    Exact line comparisons need only their specified J values. Otherwise a
    conservative Bmin Boltzmann envelope proposes a starting rotational
    domain; it never certifies convergence of the vibrational space.
    """
    path=Path(bundle).resolve();b=json.loads(path.read_text())
    model=ContractedRovibModel.from_dict(json.loads((path.parent/b['model']).read_text()))
    T=float(temperature_K)
    if not np.isfinite(T) or T<=0 or not 0<rotational_tail_target<1:
        raise ValueError('positive temperature and a fractional rotational-tail target required')
    selectors=[comp[side] for comp in comparisons for side in ('numerator','denominator')]
    exact=bool(selectors) and all('lower_J' in s and 'upper_J' in s for s in selectors)
    origin='user override'
    if j_max is None:
        if exact:
            j_max=max(1,max(int(s[k]) for s in selectors for k in ('lower_J','upper_J')))
            origin='all requested line endpoints'
        else:
            minimum=min(min(s.rotor.A_MHz,s.rotor.B_MHz,s.rotor.C_MHz) for s in model.states)/CM_TO_MHZ
            grid=np.arange(0,max(1000,maximum_j*10)+1,dtype=float)
            envelope=(2*grid+1)**2*np.exp(-minimum*grid*(grid+1)/(K_CM_K*T))
            # Denominator >= one populated rotational ground level. This is
            # conservative for a rigid rotor, not a bound with distortion.
            tails=np.cumsum(envelope[::-1])[::-1]*len(model.states)
            eligible=np.flatnonzero(tails[2:]<rotational_tail_target)+1
            if not len(eligible) or eligible[0]>maximum_j:
                raise MemoryError('automatic rotational domain exceeds the declared J cap')
            j_max=int(eligible[0]);origin='conservative rigid-rotor Boltzmann envelope; expansion check required'
    request=dict(schema=REQUEST_SCHEMA,bundle=str(path),outdir=str(Path(outdir).resolve()),
        temperature_K=T,j_max=j_max,population_energy_source='calculated',
        allowed_compute_hosts=list(allowed_compute_hosts),memory_budget_bytes=memory_budget_bytes,
        comparisons=list(comparisons),automatic_choices=dict(j_max_origin=origin,
            rotational_tail_target=rotational_tail_target,maximum_j=maximum_j,
            editable=True,thermal_convergence_certified=False))
    return request


def run_thermal_rovibrational_workflow(request):
    """Evaluate P/Q/R lines with both endpoint transformations and spin.

    ``request`` is a JSON path or mapping. Output is normalized on the
    declared finite J/vibrational domain, and does not claim convergence
    from a small population in its top shell alone.
    """
    if isinstance(request,(str,Path)):
        request_path=Path(request).resolve()
        req=json.loads(request_path.read_text()); base=request_path.parent
    else:
        req=dict(request); base=Path.cwd()
    if req.get('schema')!=REQUEST_SCHEMA:
        raise ValueError('unsupported thermal rovibrational request')
    host=platform.node()
    if host not in req.get('allowed_compute_hosts',[]):
        raise RuntimeError('compute host identity is not explicitly qualified for this request')
    T=float(req['temperature_K']); jmax=req['j_max']; budget=req['memory_budget_bytes']
    if (not np.isfinite(T) or T<=0 or isinstance(jmax,bool) or not isinstance(jmax,int)
            or jmax<1 or isinstance(budget,bool) or not isinstance(budget,int) or budget<=0):
        raise ValueError('positive finite temperature, integer J>=1 and memory budget required')
    if req.get('population_energy_source')!='calculated':
        raise ValueError('this protocol uses calculated population energies only')
    path=(base/req['bundle']).resolve(); b=json.loads(path.read_text())
    if b.get('schema')!=BUNDLE_SCHEMA or b.get('moment_basis')!='diabatic_products':
        raise ValueError('TRINITY common diabatic bundle required')
    if set(b.get('sha256',{}))!={b['model'],b['moments']}:
        raise ValueError('hashes for both LOCK Hamiltonian and dipoles are required')
    for name,expected in b['sha256'].items():
        if _digest(path.parent/name)!=expected:
            raise ValueError('frozen TRINITY bundle hash mismatch')
    model=ContractedRovibModel.from_dict(json.loads((path.parent/b['model']).read_text()))
    n=len(model.states); maxdim=n*(2*jmax+1)
    # Conservative allowance for eigensolver workspace, retained blocks,
    # three E1 matrices and transformed arrays. Check BEFORE allocations.
    estimated=24*16*maxdim**2
    if estimated>budget:
        raise MemoryError(f'LOCK dense workflow needs an estimated {estimated} bytes; budget={budget}')
    with np.load(path.parent/b['moments'],allow_pickle=False) as data:
        moments=_hermitian(data['moments_debye'],(3,n,n),'transition dipoles')
        spin=np.asarray(data['spin_weights_K_parity'],float)
        hw_left=data['herman_wallis_left_debye'] if 'herman_wallis_left_debye' in data else None
        hw_right=data['herman_wallis_right_debye'] if 'herman_wallis_right_debye' in data else None
    if (hw_left is None)!=(hw_right is None):raise ValueError('both Herman-Wallis endpoints are required')
    if hw_left is not None:
        if (hw_left.shape!=(3,3,3,n,n) or hw_right.shape!=hw_left.shape
                or not np.all(np.isfinite(hw_left)) or not np.all(np.isfinite(hw_right))
                or not np.allclose(hw_right,hw_left.conj().swapaxes(-1,-2),atol=1e-12)):
            raise ValueError('invalid Hermitian paired Herman-Wallis coefficients')
    if spin.shape!=(n,2) or np.any(spin<0) or not np.all(np.isfinite(spin)):
        raise ValueError('invalid nuclear spin weights')
    out=(base/req['outdir']).resolve(); out.mkdir(parents=True,exist_ok=True)
    from . import contracted_rovib, native_rotor
    kernel_hashes={str(p):_digest(p) for p in (Path(contracted_rovib.__file__),Path(native_rotor.__file__))}
    # Eigensystems depend on the Hamiltonian, not on dipole/temperature controls.
    identity=hashlib.sha256(json.dumps(dict(model_sha256=b['sha256'][b['model']],kernels=kernel_hashes),sort_keys=True).encode()).hexdigest()
    checkpoint=out/'blocks'; checkpoint.mkdir(exist_ok=True)
    blocks=[]; resumed=[]
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        for J in range(jmax+1):
            saved=checkpoint/f'J_{J:04d}.npz'
            if saved.exists():
                with np.load(saved,allow_pickle=False) as d:
                    if str(d['identity'])!=identity:
                        raise ValueError('checkpoint belongs to a different frozen bundle or J domain')
                    E=d['energies_cm']; U=d['vectors']; labels=d['labels']; purity=d['parent_purity']
                resumed.append(J)
            else:
                block=solve_contracted_rovib(model,j_values=[J]).blocks[0]
                E=block.energies_MHz/CM_TO_MHZ; U=block.vectors
                labels=np.array([[l.vibrational_parent,l.Ka,l.Kc] for l in block.levels],int)
                purity=np.array([l.parent_purity for l in block.levels])
                temporary=saved.with_suffix('.tmp.npz')
                np.savez_compressed(temporary,identity=identity,energies_cm=E,vectors=U,labels=labels,parent_purity=purity)
                temporary.replace(saved)
            dim=n*(2*J+1)
            if (E.shape!=(dim,) or U.shape!=(dim,dim) or labels.shape!=(dim,3)
                    or purity.shape!=(dim,) or not np.all(np.isfinite(E))
                    or not np.allclose(U.conj().T@U,np.eye(dim),atol=1e-9)):
                raise ValueError('invalid LOCK eigensystem checkpoint')
            weights=spin[:,np.abs(np.arange(-J,J+1))%2].reshape(-1)
            # Exact spin-sector projection removes only roundoff leakage in
            # resolved columns. Arbitrary mixing at an unresolved degeneracy
            # is rejected, rather than assigned a fractional spin weight.
            expectation=np.real(np.sum(U.conj()*(weights[:,None]*U),axis=0))
            sectors=np.unique(weights)
            chosen=sectors[np.argmin(abs(expectation[None,:]-sectors[:,None]),axis=0)]
            leakage=float(np.max(abs(np.where(weights[:,None]!=chosen[None,:],U,0)),initial=0))
            if leakage>1e-7:
                raise ValueError('unresolved nuclear-spin mixing requires symmetry-block diagonalization')
            projected=np.where(weights[:,None]==chosen[None,:],U,0)
            projected/=np.linalg.norm(projected,axis=0)[None,:]
            if not np.allclose(projected.conj().T@projected,np.eye(dim),atol=1e-10):
                raise ValueError('spin projection exceeds numerical roundoff')
            U=projected
            W=U.conj().T@(weights[:,None]*U)
            if not np.allclose(W,np.diag(np.diag(W)),atol=1e-7):
                raise ValueError('Hamiltonian/eigenvectors do not resolve declared nuclear spin sectors')
            blocks.append(dict(J=J,E=E,U=U,labels=labels,purity=purity,spin=np.diag(W).real))
        E0=min(bk['E'].min() for bk in blocks)
        partition=sum((2*bk['J']+1)*np.dot(bk['spin'],np.exp(-(bk['E']-E0)/(K_CM_K*T))) for bk in blocks)
        if not np.isfinite(partition) or partition<=0:
            raise ValueError('invalid finite-domain partition sum')
        rows=[]
        zero=float(req.get('strength_zero_D2',1e-18))
        if not np.isfinite(zero) or zero<0:
            raise ValueError('nonnegative finite strength-zero threshold required')
        for il,low in enumerate(blocks):
            for up in blocks[il:il+2]:
                jl,ju=low['J'],up['J']
                if jl==ju==0: continue
                operator=sum(np.kron(moments[k],dipole_transition_matrix(jl,ju,axis,model.states[0].rotor.representation))
                             for k,axis in enumerate(('a','b','c')))
                M0=low['U'].conj().T@operator@up['U']
                M=M0
                if hw_left is not None:
                    from .herman_wallis import herman_wallis_operator
                    correction=herman_wallis_operator(hw_left,hw_right,jl,ju,model.states[0].rotor.representation)
                    M=M0+low['U'].conj().T@correction@up['U']
                for a,bidx in np.argwhere(abs(M)**2>zero):
                    if low is up and bidx<=a: continue
                    left,right=low,up; l,u=int(a),int(bidx)
                    if left['E'][l]>right['E'][u]: left,right,l,u=right,left,u,l
                    gap=float(right['E'][u]-left['E'][l])
                    if gap<=0: continue
                    sw=float(left['spin'][l]); swu=float(right['spin'][u])
                    if not np.isclose(sw,swu,atol=1e-7):
                        raise ValueError('E1 operator connects different nuclear spin sectors')
                    if sw<=0: continue
                    S=float(abs(M[a,bidx])**2)
                    A=float(A_CM_DEBYE*gap**3*S/(2*right['J']+1))
                    intensity=float(A*(2*right['J']+1)*sw/(8*np.pi*c*100*gap**2*partition)
                        *np.exp(-(left['E'][l]-E0)/(K_CM_K*T))*(-np.expm1(-gap/(K_CM_K*T))))
                    rows.append(dict(wavenumber_cm=gap,A_s_inverse=A,
                        absorption_cm_per_molecule=intensity,strength_D2=S,spin_weight=sw,
                        lower_J=left['J'],upper_J=right['J'],
                        lower_index=l,upper_index=u,
                        lower_parent_purity=float(left['purity'][l]),upper_parent_purity=float(right['purity'][u]),
                        lower_label=left['labels'][l].tolist(),upper_label=right['labels'][u].tolist()))
                    if hw_left is not None:
                        S0=float(abs(M0[a,bidx])**2)
                        rows[-1].update(strength_without_HW_D2=S0,
                            absorption_without_HW_cm_per_molecule=intensity*S0/S)
    lines=out/'lines.json'
    lines.write_text(json.dumps(dict(schema='matrix.lock.thermal_lines.v1',lines=rows),indent=2)+'\n')
    top=(2*jmax+1)*np.dot(blocks[-1]['spin'],np.exp(-(blocks[-1]['E']-E0)/(K_CM_K*T)))/partition
    result=dict(schema=RESULT_SCHEMA,protocol_id=PROTOCOL_ID,host=host,
        temperature_K=T,j_max=jmax,vibrational_states=n,finite_partition_sum=float(partition),
        top_J_population_fraction=float(top),thermal_domain_converged=False,
        convergence_note='Compare expanded J and vibrational domains; top-shell population alone is not a convergence certificate.',
        population_energy_source='calculated',coriolis_treatment=b['coriolis_treatment'],
        lines=len(rows),resumed_J_blocks=resumed,estimated_memory_bytes=estimated,
        bundle_sha256=_digest(path),lines_sha256=_digest(lines),new_electronic_jobs=0,
        strength_zero_D2=zero,
        checkpoint_identity=identity)
    result['herman_wallis']=b.get('herman_wallis',{'included':False})
    def selected(selector):
        allowed={'lower_parent','upper_parent','lower_J','upper_J','lower_Ka','upper_Ka','lower_Kc','upper_Kc',
                 'wavenumber_min_cm','wavenumber_max_cm'}
        if not selector or set(selector)-allowed:
            raise ValueError('explicit supported line/band selector required')
        def matches(row):
            for key,value in selector.items():
                if key=='wavenumber_min_cm':
                    if row['wavenumber_cm']<value: return False
                elif key=='wavenumber_max_cm':
                    if row['wavenumber_cm']>value: return False
                elif key.endswith('_parent') or key.endswith('_Ka') or key.endswith('_Kc'):
                    side,kind=key.split('_'); index={'parent':0,'Ka':1,'Kc':2}[kind]
                    if row[side+'_label'][index]!=value: return False
                elif row[key]!=value: return False
            return True
        return [row for row in rows if matches(row)]
    comparisons=[]
    for comparison in req.get('comparisons',[]):
        numerator,denominator=[selected(comparison[k]) for k in ('numerator','denominator')]
        if not numerator or not denominator:
            raise ValueError('requested observable has missing numerator or denominator endpoints')
        ratio=sum(r['absorption_cm_per_molecule'] for r in numerator)/sum(r['absorption_cm_per_molecule'] for r in denominator)
        record=dict(name=comparison['name'],ratio=ratio,numerator_lines=len(numerator),denominator_lines=len(denominator),
                    minimum_parent_purity=min(min(r['lower_parent_purity'],r['upper_parent_purity']) for r in numerator+denominator))
        if hw_left is not None:
            ratio0=sum(r['absorption_without_HW_cm_per_molecule'] for r in numerator)/sum(r['absorption_without_HW_cm_per_molecule'] for r in denominator)
            record.update(ratio_without_HW=ratio0,HW_relative_ratio_change=ratio/ratio0-1)
        if 'observed_ratio' in comparison:
            observed=float(comparison['observed_ratio'])
            if not np.isfinite(observed) or observed<=0: raise ValueError('positive observed ratio required')
            record.update(observed_ratio=observed,relative_residual=ratio/observed-1)
        comparisons.append(record)
    result['comparisons']=comparisons
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request',type=Path,required=True)
    print(json.dumps(run_thermal_rovibrational_workflow(p.parse_args().request),indent=2))


if __name__=='__main__':
    main()
