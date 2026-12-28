"""Canonical full parent reference: all F2/F3/F4 couplings and exact tree."""
from pathlib import Path
import os,sys,json,hashlib,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.adiabatic_reference import minimum_reference_quartic


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote reference contraction only')
    root=ROOT/'physical_mean_bath';chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()));order=json.loads((root/'coordinates.json').read_text())['bath_order']
    parent=np.load(ROOT/'parent_cartesian_field.npz');old=parent['coordinates_angstrom'];x=chart.path.geometry(np.zeros(4));u,_,vt=np.linalg.svd((old-old.mean(0)).T@(x-x.mean(0)));sign=np.eye(3);sign[-1,-1]=np.linalg.det(u@vt);R=u@sign@vt;T=np.kron(np.eye(9),R);cm=219474.6313632;bohr=.529177210903
    F2=T.T@parent['F2']@T*cm/bohr**2;F3=np.einsum('ijk,ia,jb,kc->abc',parent['F3'],T,T,T,optimize=True)*cm/bohr**3;F4=np.einsum('ijkl,ia,jb,kc,ld->abcd',parent['F4'],T,T,T,T,optimize=True)*cm/bohr**4
    mass=np.load(ROOT/'analytic_4D/native_source.npz')['masses_amu']
    def source_eckart(geometry,first,second):
        jet=base.mass_eckart_cartesian_jet(geometry,x,mass,first.reshape(9,3,-1),second.reshape(9,3,first.shape[1],first.shape[1]))
        return dict(geometry_A=jet['coordinates_angstrom'],first=jet['tangents'].reshape(27,-1),second=jet['second_derivatives'].reshape(27,first.shape[1],first.shape[1]))
    result=minimum_reference_quartic(chart.path,order,F2,F3,F4,jet_transport=source_eckart);arrays={k:v for k,v in result.items() if isinstance(v,np.ndarray)};report={k:v for k,v in result.items() if not isinstance(v,np.ndarray)}
    report.update(parent_field_sha256=hashlib.sha256((ROOT/'parent_cartesian_field.npz').read_bytes()).hexdigest(),new_QM=0,full_F4_preserved_shape=list(parent['F4'].shape),maximum_Hbb_second=float(abs(result['reference_Hbb_second']).max()),quartic_anchor_is_archived_field_model=True)
    if report['eliminated_cross_residual']>1e-7 or report['reference_Hessian_residual']>1e-7 or report['reference_Hbb_first_check']>1e-3:raise ValueError(report)
    np.savez_compressed(root/'full_minimum_reference_eckart.npz',**arrays);base.save(root/'full_minimum_reference_eckart_audit.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
