"""Compare the prescribed rotational geometry to existing relaxed sources.

Only archived geometries and the analytic Fourier path are used. This audit
does not fit measured constants, change structural predicates or acquire QM.
"""
import argparse,json,os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('chart','path','source','reference','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--consistent',action='store_true',help='Use instantaneous terminal axes and exact intrinsic dihedrals')
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from scipy.optimize import brentq
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.full_metric import KINETIC_CM_AMU_ANGSTROM2
    from matrix_gaussian import read_gaussian_fchk
    from matrix_dvr.terminal_angle_path import TerminalAnglePath
    cfg=json.loads(a.chart.read_text());tree=InternalTreeChart(tuple(cfg['tree']['order']),tuple(map(tuple,cfg['tree']['references'])))
    q0=np.array(cfg['reference_values']);active=np.array(cfg['active_indices']);ref=tree.geometry(q0)
    mass=np.array(read_gaussian_fchk(a.reference).masses_amu);jet=tree.cartesian_jet(ref)
    d0=jet['tangent'][:,active[:3]].reshape(len(mass),3,3)
    z=np.load(a.path);path=np.array([tree.geometry(tree.values(x)) for x in z['coordinates_A'][:-1]])
    embedding=TerminalAnglePath.from_samples(tree,q0,active,z['phi_rad'],z['coordinates_A'])
    modes=np.fft.fftfreq(len(path),d=1/len(path));coeff=np.fft.fft(path,axis=0)/len(path)
    def water(theta):return np.einsum('k,kia->ia',np.exp(1j*modes*(theta-z['phi_rad'][0])),coeff).real
    def qwater(theta):return np.angle(np.exp(1j*(tree.values(water(theta))[active[3]]-q0[active[3]])))
    def constants(x):
        r=x-np.average(x,axis=0,weights=mass);I=np.eye(3)*np.einsum('i,ia,ia->',mass,r,r)-np.einsum('i,ia,ib->ab',mass,r,r)
        return KINETIC_CM_AMU_ANGSTROM2*29979.2458/2/np.linalg.eigvalsh(I)
    source=np.load(a.source);rows=[];angles=np.linspace(-np.pi,np.pi,1025)
    water_values=np.array([qwater(t) for t in angles])
    for index,(q,observed) in enumerate(zip(source['q'],source['geometry_A'])):
        diff=lambda theta:np.angle(np.exp(1j*(qwater(theta)-q[3])))
        values=np.angle(np.exp(1j*(water_values-q[3])));cross=np.flatnonzero((values[:-1]*values[1:]<=0)&(abs(values[1:]-values[:-1])<np.pi))
        if not len(cross):raise ValueError('Source water coordinate not covered by the archived path interval')
        candidates=[brentq(diff,angles[j],angles[j+1],xtol=1e-13) for j in cross];theta=min(candidates,key=abs)
        x=water(theta)
        for i,coordinate in enumerate(active[:3]):
            _,b,c,h=tree.primitives[coordinate].atoms;axis=ref[b]-ref[c];axis/=np.linalg.norm(axis)
            center=ref[c]+axis*np.dot(ref[h]-ref[c],axis);radial=ref[h]-center
            x[h]=center+np.cos(q[i])*radial+np.sin(q[i])*d0[h,:,i]
        if a.consistent:x=embedding.evaluate(np.array([[*q[:3],theta]]))['geometry_A'][0]
        actual=np.angle(np.exp(1j*(tree.values(x)[active]-q0[active])))
        mismatch=float(abs(np.angle(np.exp(1j*(actual-q)))).max())
        original=constants(x);relaxed=constants(observed)
        frozen_R=float(np.linalg.norm(x[7]-x[2]));relaxed_R=float(np.linalg.norm(observed[7]-observed[2]))
        rows.append(dict(source_index=index,q_radian=q.tolist(),path_angle_radian=float(theta),active_match_error_radian=mismatch,
            actual_active_q_radian=actual.tolist(),active_coordinates_match=bool(mismatch<=1e-8),
            prescribed_ABC_MHz=original.tolist(),relaxed_ABC_MHz=relaxed.tolist(),
            relaxed_minus_prescribed_B_plus_C_MHz=float(sum(relaxed[1:])-sum(original[1:])),
            prescribed_N_Ow_A=frozen_R,relaxed_N_Ow_A=relaxed_R,
            N_Ow_change_A=relaxed_R-frozen_R,validation=bool(source['validation'][index])))
    a.output.mkdir(parents=True,exist_ok=True)
    derivative_audit=[]
    for point in (np.zeros(4),np.array([.2,-.1,.15,.7])):
        analytic=embedding.evaluate(point[None],second=True)
        for step in (1e-4,5e-5):
            first=[];second=[]
            for j in range(4):
                shift=np.eye(4)[j]*step;plus=embedding.evaluate((point+shift)[None]);minus=embedding.evaluate((point-shift)[None])
                first.append((plus['geometry_A'][0]-minus['geometry_A'][0])/(2*step))
                second.append((plus['tangents'][0]-minus['tangents'][0])/(2*step))
            derivative_audit.append(dict(point=point.tolist(),step=step,first_error=float(abs(np.stack(first,axis=-1)-analytic['tangents'][0]).max()),second_error=float(abs(np.stack(second,axis=-1)-analytic['second_derivatives'][0]).max())))
    if a.consistent and max(r['active_match_error_radian'] for r in rows)>1e-8:raise ValueError('Consistent embedding fails the primitive identity audit')
    result=dict(new_QM=0,consistent_embedding=a.consistent,scope='Direct geometry comparison at requested active coordinates; realized-coordinate discrepancies are reported explicitly, not a DVR average or a new SE',rows=rows,derivative_audit=derivative_audit)
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
