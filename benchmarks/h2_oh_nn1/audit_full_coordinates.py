"""Full six-coordinate path audit; no physical LAM assignment is made.

All points belong to the already declared IRC mesh. Independent Cartesian
finite-difference controls are cached once and reused for every coordinate
comparison. These are derivative checks on NN1, not angular DVR acquisition.
"""
from pathlib import Path
import argparse
import json
import pickle
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_benchmark import (NN1, MASS, BOHR_ANG, EH_KCAL, CM_PER_HARTREE,
    Provider, verified_host, save, definition, gradient, hessian, rigid_basis)
import numpy as np
from scipy.linalg import null_space
from matrix_smith.evaluation import build_gic_b_matrix
from matrix_smith.frozen_gic_realization import frozen_gic_realization
from matrix_smith.curvilinear_hessian import curvilinear_hessian
from matrix_gf.local_lam import conditional_metric_jet
from matrix_gf.tunneling_path import internal_connection, irc_transverse_constraint
from matrix_gf.reaction_path import sonic_transverse_modes


class QuadraticJet:
    """Reuse a measured Cartesian two-jet for coordinate-only operations."""
    def __init__(self, x, energy, g, h):self.x,self.e,self.g,self.h=x,energy,g,h
    def __call__(self,x):
        dx=(np.asarray(x)-self.x).ravel()
        return (self.e+self.g@dx+.5*dx@self.h@dx)*EH_KCAL


def audit(source, output):
    host=verified_host();folder=output/'full_coordinate_audit';folder.mkdir(exist_ok=True)
    data=json.loads((output/'stationary.json').read_text())
    saddle=np.array(data['coordinates_angstrom']);d=definition(saddle,output)
    solution=pickle.loads((output/'path/irc_-1.pickle').read_bytes())
    pes=NN1(source,output/'build');roots=np.repeat(np.sqrt(MASS),3)
    rows=[]
    for arc in (0.,-.8,-1.,-1.3):
        x=saddle if arc==0 else (solution.sol(-arc)/roots).reshape(4,3)
        raw=folder/f'cartesian_{arc:+.3f}.npz'
        if raw.exists():
            packet=dict(np.load(raw))
            if (not np.allclose(packet['xyz'],x,rtol=0.,atol=1e-12)
                    or json.loads(str(packet['source_sha256']))!=pes.hashes):
                raise ValueError('cached Cartesian derivative identity differs; preserve the original audit')
        else:
            # Independent smaller Cartesian stencils than field acquisition.
            g=(4*gradient(lambda z:pes(z.reshape(4,3)),x.ravel(),h=.0005)
                 -gradient(lambda z:pes(z.reshape(4,3)),x.ravel(),h=.001))/3/EH_KCAL
            h1=hessian(pes,x,.002)/EH_KCAL;h2=hessian(pes,x,.004)/EH_KCAL
            packet=dict(xyz=x,energy=pes.hartree(x),gradient=g,
                hessian=(4*h1-h2)/3,hessian_fine=h1,hessian_coarse=h2,
                source_sha256=json.dumps(pes.hashes),compute_host=host)
            np.savez_compressed(raw,**packet)
        g=packet['gradient'];h=packet['hessian'];x=packet['xyz']
        frame=null_space(rigid_basis(x,MASS).T)
        model=QuadraticJet(x,float(packet['energy']),g,h)
        provider=Provider(model,x,np.full(6,1000.),frame,'internal',d,masses=MASS)
        realization=frozen_gic_realization(d,x,MASS,provider.L,folder/'geometry')
        _,A,A2=realization(np.zeros(6))
        H=curvilinear_hessian(h,A,g,second_back_transform=A2)
        force=A.T@g
        measured=provider.packet(np.zeros(6),2)
        metric=conditional_metric_jet(lambda q:realization(q)[1],MASS,6)
        fine_metric=conditional_metric_jet(lambda q:realization(q)[1],MASS,6,step=.0075)
        G,cov,gamma=internal_connection(metric[0],metric[1])
        scale_error=float(np.max(abs(G-BOHR_ANG**2*np.linalg.inv(A.T@(roots[:,None]**2*A)))))
        B=np.array(build_gic_b_matrix(d,coordinates_angstrom=x).rows)
        reactive=[i for i,c in enumerate(d.gics) if c.family=='TS_REACTION_DISTANCE']
        normal=(B[reactive[0]]-B[reactive[1]])/roots
        if arc==0:
            tangent=np.linalg.lstsq(A,np.array(data['mass_weighted_modes'])[:,0]*BOHR_ANG/roots,rcond=None)[0]
        else:tangent=G@force
        tangent/=np.sqrt(tangent@cov@tangent)
        constraint=irc_transverse_constraint(G,tangent)
        true_section=null_space(constraint[None,:])
        cart_tangent=roots*(A@tangent)/BOHR_ANG
        overlap=float(abs(normal@cart_tangent)/np.linalg.norm(normal))
        r=dict(arc_A_sqrt_amu=arc,rank=d.rank,
            inverse_chart_rank=int(np.linalg.matrix_rank(A)),
            inverse_chart_condition=float(np.linalg.cond(roots[:,None]*A)),
            metric_algebra_error=scale_error,
            analytic_vs_provider_pullback_max_cm=float(np.max(abs(H-measured['hessian']/CM_PER_HARTREE))*CM_PER_HARTREE),
            progress_constraint_vs_IRC_normal_overlap=overlap,
            IRC_constraint_covector=constraint,
            IRC_section_orthogonality_error=float(max(abs(tangent@cov@true_section))),
            raw_GIC_augmented_condition=float(np.linalg.cond(np.vstack((B,provider.chart.rigid_constraint_rows)))),
            coordinate_families=[c.family for c in d.gics],physical_LAM_assigned=False)
        for label,gm in (('standard_metric',metric),('fine_metric',fine_metric)):
            _,_,connection=internal_connection(gm[0],gm[1])
            Hcov=H-np.einsum('kij,k->ij',connection,force)
            for name,tensor in (('internal_surface',H),('covariant',Hcov)):
                modes=sonic_transverse_modes(tensor,gm[0],tangent,gradient=force)
                r[label+'_'+name+'_frequencies_cm']=modes.frequencies_cm
                if label=='standard_metric':
                    # An invertible linear change preserves the same physical
                    # transverse surface and must not change its frequencies.
                    R=np.diag([.7,.9,1.1,1.3,1.5,1.7]);Ri=np.linalg.inv(R)
                    control=sonic_transverse_modes(Ri.T@tensor@Ri,R@gm[0]@R.T,
                        R@tangent,gradient=Ri.T@force)
                    r[name+'_linear_gauge_max_difference_cm']=float(max(abs(control.frequencies_cm-modes.frequencies_cm)))
        r['direct_internal_surface_stencil_controls_cm']=[]
        for hx in (packet['hessian_fine'],packet['hessian_coarse']):
            hh=curvilinear_hessian(hx,A,g,second_back_transform=A2)
            r['direct_internal_surface_stencil_controls_cm'].append(sonic_transverse_modes(hh,G,tangent,gradient=force).frequencies_cm)
        cart_frame=null_space(rigid_basis(x,MASS).T)
        cart_tangent=cart_frame.T@(roots*(A@tangent));cart_tangent/=np.linalg.norm(cart_tangent)
        cart_section=cart_frame@null_space(cart_tangent[None,:])
        eig=np.linalg.eigvalsh(cart_section.T@(h/roots[:,None]/roots[None,:])@cart_section)
        from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
        cart_freq=np.sign(eig)*np.sqrt(abs(eig))*HESSIAN_EIGENVALUE_TO_CM*BOHR_ANG
        r['independent_Cartesian_transverse_frequencies_cm']=cart_freq
        r['covariant_vs_Cartesian_max_difference_cm']=float(max(abs(cart_freq-np.array(r['fine_metric_covariant_frequencies_cm']))))
        # Check Hessian pullback by differentiating the measured quadratic
        # Cartesian field along the declared curved internal section.
        mode=sonic_transverse_modes(H,G,tangent,gradient=force).sonic_modes[:,0]
        mode/=np.linalg.norm(roots*(A@mode))
        differences=[]
        for step in (.002,.001,.0005,.00025,.000125):
            ep=model(realization(step*mode)[0])/EH_KCAL
            em=model(realization(-step*mode)[0])/EH_KCAL
            fd=(ep-2*float(packet['energy'])+em)/step**2
            differences.append(dict(step_A_sqrt_amu=step,relative_error=float(abs(fd-mode@H@mode)/max(abs(mode@H@mode),1e-12))))
        r['curved_section_chain_rule_controls']=differences
        rows.append(r);save(folder/'audit.json',dict(compute_host=host,rows=rows,
            full_internal_rank=6,transverse_dimension=5,physical_LAM_assigned=False,
            new_angular_DVR_samples=0,original_coordinate_functions_retained=True))
        print(arc,r['standard_metric_internal_surface_frequencies_cm'],
            'covariant',r['standard_metric_covariant_frequencies_cm'],'progress overlap',overlap,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();audit(a.source,a.output)
