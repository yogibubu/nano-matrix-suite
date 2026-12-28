"""Inspect geometry-anchored reflection symmetry using existing torsional E/G.

No electronic jobs or held-out observations enter the coefficient fit.
Architect supplies the periodic representation and derivative rows.
"""
from pathlib import Path
import argparse, importlib.util, json, socket, sys
import numpy as np
from scipy.linalg import null_space
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_gf.harmonic import CM_PER_HARTREE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('observations',type=Path)
    p.add_argument('fourier_module',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Oracle required')
    spec=importlib.util.spec_from_file_location('architect_reflection_fit',a.fourier_module)
    ref=importlib.util.module_from_spec(spec);sys.modules[spec.name]=ref;spec.loader.exec_module(ref)
    source=json.loads(a.observations.read_text());result={'host':socket.getfqdn(),'new_electronic_jobs':0,'states':{}}
    for state,record in source['states'].items():
        data=record['observations'];anchor=data[0]
        xyz=np.asarray(_read_fchk_blocks(Path(anchor['path']))['Current cartesian coordinates']).reshape(-1,3)
        normals=[];rms=[]
        for ids in (range(6),range(6,12),range(12,18)):
            pts=xyz[list(ids)];_,s,v=np.linalg.svd(pts-pts.mean(axis=0));normals.append(v[-1]);rms.append(float(s[-1]/np.sqrt(6)))
        phase=[]
        for (left,right),normal in zip(((0,6),(9,12)),(normals[0],normals[2])):
            axis=xyz[right]-xyz[left];axis/=np.linalg.norm(axis)
            theta=np.arctan2(axis@np.cross(normals[1],normal),normals[1]@normal)
            phase.append((theta+np.pi/2)%np.pi-np.pi/2)
        candidates=[]
        for order in (1,2,3,4,5,6):
            for coupled in (0,1,2):
                if coupled>order:continue
                waves=[(2*k,0) for k in range(1,order+1)]+[(0,2*k) for k in range(1,order+1)]
                waves += [(2*k,2*l) for k in range(1,coupled+1) for l in range(-coupled,coupled+1) if l]
                def row(q,d=()):return ref._fourier_constraint_row(np.asarray(q)+phase,waves,d)[:len(waves)+1]
                constraint=np.array([row([0,0],d) for d in ((),(0,),(1,))]);target=np.r_[0.,anchor['gradient']]
                particular=np.linalg.lstsq(constraint,target,rcond=1e-12)[0];free=null_space(constraint)
                design=[];y=[]
                for point in data:
                    if point['purpose']!='fit':continue
                    design.extend([row(point['phases'],d) for d in ((),(0,),(1,))]);y.extend([point['energy']-anchor['energy'],*point['gradient']])
                design=np.asarray(design);y=np.asarray(y);reduced=design@free;rank=int(np.linalg.matrix_rank(reduced)) if free.shape[1] else 0
                c=particular+free@np.linalg.lstsq(reduced,y-design@particular,rcond=1e-12)[0]
                errors={}
                for purpose in ('fit','validation'):
                    ev=[];gv=[]
                    for point in data:
                        if point['purpose']!=purpose:continue
                        ev.append((row(point['phases'])@c-point['energy']+anchor['energy'])*CM_PER_HARTREE)
                        gv.extend([(row(point['phases'],(j,))@c-point['gradient'][j])*CM_PER_HARTREE for j in range(2)])
                    errors[purpose]={'maximum_energy_error_cm':float(max(abs(np.asarray(ev)))),'maximum_gradient_error_cm_per_rad':float(max(abs(np.asarray(gv))))}
                candidates.append({'axial_order':order,'coupled_order':coupled,'free_parameters':free.shape[1],'fit_rank':rank,'waves':waves,'cosine_coefficients':c.tolist(),'errors':errors,
                    'qualified':rank==free.shape[1] and errors['validation']['maximum_energy_error_cm']<=50 and errors['validation']['maximum_gradient_error_cm_per_rad']<=250})
        result['states'][state]={'reflection_origin_radian':phase,'ring_plane_rms_bohr':rms,'candidates':candidates}
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({s:[{k:c[k] for k in ('axial_order','coupled_order','free_parameters','fit_rank','errors','qualified')} for c in r['candidates']] for s,r in result['states'].items()},indent=2))


if __name__=='__main__':main()
