"""Physical primitive reparametrizations of the same frozen ESALC-I fields.

Retain all generated tensor entries and the transformed kinetic scalar.
This tests a fixed constrained manifold, not different dividing surfaces.
"""
from pathlib import Path
from dataclasses import replace
import argparse
import json
import pickle
import socket
import sys


def run(job, choice):
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('Verified Oracle required')
    from oh_ch3oh_periodic_geometry import configure_dvr
    configure_dvr(job)
    for p in sorted((job/'rate_owner/packages').glob('*/src')):sys.path.insert(0,str(p))
    import numpy as np
    from matrix_gf.primitive_reparametrization import PrimitiveReparametrization
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, _modalize_sonic_field
    from matrix_trinity.transition_state import TransitionStateField, solve_transition_state_normal_form
    from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy, saddle_channel_ground_energy
    from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
    from matrix_trinity.hdc_polynomial import sam_hdc_polynomial_energy, transition_state_hdc_polynomial_energy
    from matrix_trinity.statistical_partition import matched_occupation_partition
    from matrix_trinity.mixed_statistical import occupation_shells
    from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_smith.native_displacement import NativeInternalDisplacement
    from acquire_oh_ch3oh_internal_fields import save, digest
    root=job/'output/CH_revdsd_Stanton_continuation_v2/coordinate_choices'/choice
    root.mkdir(parents=True,exist_ok=True)
    cm=219474.6313705; beta=1.4387768775039338/np.array([200.,250.,298.,350.,400.,500.,600.])
    class SpecifiedInverseJet(PrimitiveReparametrization):
        def inverse_derivatives(self):return self.explicit_derivatives
    def linear(f,T):
        L=np.linalg.inv(T)
        return dict(hessian=L.T@f['hessian']@L,
            cubic=np.einsum('abc,ai,bj,ck->ijk',f['cubic'],L,L,L,optimize=True),
            quartic=np.einsum('abcd,ai,bj,ck,dl->ijkl',f['quartic'],L,L,L,L,optimize=True),
            G=T@f['G']@T.T,
            G1=np.einsum('ia,jb,abc,ck->ijk',T,T,f['G1'],L,optimize=True),
            G2=np.einsum('ia,jb,abcd,ck,dl->ijkl',T,T,f['G2'],L,L,optimize=True),scalar=float(f['scalar']))
    def reparametrize(f,mapping):
        n=len(f['hessian'])
        g,h,c,q=mapping.transform_potential_jet(np.zeros(n),f['hessian'],f['cubic'],f['quartic'])
        G,G1,G2,U=mapping.transform_metric_jet(f['G'],f['G1'],f['G2'])
        return dict(hessian=h,cubic=c,quartic=q,G=G,G1=G1,G2=G2,scalar=float(f['scalar'])+U*kinetic_scale_cm())
    def native(f):return SonicVPT2Input(*(f[k] for k in ('hessian','cubic','quartic','G','G1','G2','scalar')),'semidiagonal_model')
    rows=[]
    for name in ('methanol','OH','R1_TS_1'):
        folder=job/'electronic_reference/revDSD_jun_cc_pVTZ'/name/'native_anharmonic_field'
        f=dict(np.load(folder/'field.npz')); n=len(f['hessian'])
        target=root/(name+'_field.npz')
        if not target.exists():
            if choice=='linear_mix':
                Q=np.linalg.qr(np.random.default_rng(7351).normal(size=(n,n)))[0]
                changed=linear(f,Q)
            else:
                if name=='OH':
                    b=f['xyz'][1]-f['xyz'][0];r=float(np.linalg.norm(b));unit=b/r
                    M=(np.r_[-unit,unit]@f['displacements_angstrom']).reshape(1,1)
                    functions=['R'];references=np.array([r]);already_inverse=False
                else:
                    definition=(job/'electronic_reference/revDSD_jun_cc_pVTZ/R1_TS_1/LINK_frozen_seed.xyzin' if name=='R1_TS_1' else job/'output/internal_coordinates/methanol.xyzin')
                    kernel=NativeInternalDisplacement(read_gic_definition_from_xyzin(definition),f['xyz'])
                    if kernel.combinations.shape[0]!=kernel.combinations.shape[1]:raise ValueError('independent primitive chart required')
                    selected=[i for i,p in enumerate(kernel.primitives) if p.function not in ('D','IMPD')]
                    dropped=[i for i in range(len(kernel.primitives)) if i not in selected]
                    k=kernel.value(f['xyz'])[1].T@f['displacements_angstrom']
                    full=np.linalg.solve(kernel.combinations,k)
                    if len(selected)!=n or max(abs(full[dropped]).ravel())>1e-7:raise ValueError('same frozen geometric phases required')
                    M=full[selected];functions=[kernel.primitives[i].function for i in selected];references=kernel.values[selected];already_inverse=True
                p=linear(f,M)
                # Old reciprocal displacements as functions of new linear
                # bond displacements: derivatives 1,-2/R,6/R^2,-24/R^3.
                if already_inverse:
                    d=np.zeros((4,n));d[0]=1.
                    for i,function in enumerate(functions):
                        if function=='R':d[1:,i]=[-2/references[i],6/references[i]**2,-24/references[i]**3]
                    reverse=SpecifiedInverseJet(('linear',)*n,tuple(np.zeros(n)))
                    object.__setattr__(reverse,'explicit_derivatives',d)
                    p=reparametrize(p,reverse)
                kinds=[];alpha=np.zeros(n)
                for i,function in enumerate(functions):
                    if function=='R' and choice=='morse_R':
                        kinds.append('morse_stretch');alpha[i]=2/references[i]
                    elif function=='R' and choice=='cos_A':kinds.append('inverse_distance')
                    elif function=='A' and choice=='cos_A' and abs(np.sin(references[i]))>.25:kinds.append('cosine_angle')
                    else:kinds.append('linear')
                p=reparametrize(p,PrimitiveReparametrization(tuple(kinds),tuple(references),tuple(alpha)))
                changed=linear(p,np.linalg.inv(M))
            np.savez_compressed(target,**changed)
        changed=dict(np.load(target)); before=native(f); after=native(changed)
        row=dict(case=name,choice=choice,source_sha256=digest(folder/'field.npz'),
            same_frozen_periodic_manifold=True,all_generated_quartic_entries_retained=True)
        if name=='R1_TS_1':
            path=root/'normal_form.pickle'
            if path.exists():nf=pickle.loads(path.read_bytes())
            else:
                modal=TransitionStateField.from_trinity(after,barrier_energy_cm=float(f['electronic_hartree'])*cm,basis_id='CH:coordinate:'+choice)
                nf=solve_transition_state_normal_form(modal,resonance_window_cm=100.,maximum_terms=1000000,maximum_bracket_pairs=100000000)
                path.write_bytes(pickle.dumps(nf))
            base_nf=pickle.loads((folder/'normal_form.pickle').read_bytes())
            states=np.array(list(occupation_shells(15,2)),int)
            arrays=[]
            for obj in (base_nf,nf):
                arrays.append(np.array([transition_state_hdc_polynomial_energy(obj,I).energies(states)
                    -transition_state_hdc_polynomial_energy(obj,I).zero_point_cm+saddle_channel_ground_energy(obj,I)
                    for I in (-1.,0.,1.)]))
            delta=arrays[1]-arrays[0]
            row.update(maximum_channel_A_change_cm=float(max(abs(delta[1]))),
                maximum_channel_B_change_cm=float(max(abs((delta[2]-delta[0])/2))),
                maximum_channel_C_change_cm=float(max(abs((delta[2]+delta[0])/2-delta[1]))))
        else:
            models=[]
            for field in (before,after):
                w,modes,c,q,g1,g2=_modalize_sonic_field(field)
                modal=SAMVPT2Field(w,c,q,g1,g2,field.pseudopotential_cm,'semidiagonal_model','coordinate_control')
                model=sam_hdc_polynomial_energy(modal)
                ground=anharmonic_zero_point_energy(field)
                models.append(replace(model,zero_point_cm=ground['zero_point_cm']))
            partitions=[matched_occupation_partition(m,inverse_temperatures=beta,max_total_quanta=6,max_partition_states=150000) for m in models]
            (root/(name+'_HDC_model.pickle')).write_bytes(pickle.dumps(models[1]))
            row.update(zero_point_change_cm=models[1].zero_point_cm-models[0].zero_point_cm,
                maximum_fundamental_change_cm=float(max(abs(models[1].fundamentals_cm-models[0].fundamentals_cm))),
                old_log_partition=partitions[0]['log_partition'],new_log_partition=partitions[1]['log_partition'],
                relative_partition_change=np.expm1(partitions[1]['log_partition']-partitions[0]['log_partition']))
        save(root/(name+'_comparison.json'),row)
        compact={k:v for k,v in row.items() if k not in ('old_partition','new_partition')}
        rows.append(compact);print(json.dumps(compact,default=lambda a:a.tolist()),flush=True)
    save(root/'qualification.json',dict(choice=choice,rows=rows,new_electronic_points=0,
        scope='same full local polynomial and fixed torsional manifold under invertible linear or physical primitive reparametrization; not alternate reaction dividing surfaces',
        new_DVR_angles=0))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True)
    p.add_argument('--choice',choices=['linear_mix','linear_R','morse_R','cos_A'],required=True);a=p.parse_args();run(a.job,a.choice)
