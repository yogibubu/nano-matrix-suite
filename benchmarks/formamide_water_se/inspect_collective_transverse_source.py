"""Compare single-H and collective-exchange transverse partitions without QM."""
import argparse,json,os
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','chart','reference','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Verified compute host required')
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.constrained_transverse import constrained_transverse_harmonic
    from matrix_chem.primitive_coordinates import Primitive,grad_primitive,dihedral
    from matrix_smith.models import GICPrimitive
    from matrix_zaff.primitive_second_derivative import analytic_primitive_second_derivative
    from matrix_gaussian import read_gaussian_fchk
    cfg=json.loads(a.chart.read_text());tree=InternalTreeChart(tuple(cfg['tree']['order']),tuple(map(tuple,cfg['tree']['references'])));active=np.array(cfg['active_indices']);z=np.load(a.source);order=z['coordinate_order'];mass=read_gaussian_fchk(a.reference).masses_amu
    # Both water dihedrals share the same heavy-atom axis. Their local average
    # changes by pi under H exchange and rotates both H atoms collectively.
    water=tree.primitives[active[3]];atoms=list(water.atoms)
    moving=tree.order[-1];atoms[-1]=moving;primitive=Primitive('dihedral',tuple(atoms));native=GICPrimitive('exchange_partner','exchange_partner',primitive.kind,primitive.function,tuple(i+1 for i in primitive.atoms))
    rows=[];values=[]
    for k,x in enumerate(z['geometry_A']):
        jet=tree.coordinate_jet(x);B=jet['first'];C=jet['second'];gq=np.zeros(21);gq[order]=z['gradient_hartree'][k];K=np.zeros((21,21));K[np.ix_(order,order)]=z['hessian_hartree'][k]
        g=B.T@gq;H=B.T@K@B+np.einsum('i,ijk->jk',gq,C)
        extra=grad_primitive(primitive,x).ravel();extra_second=np.zeros((27,27))
        for i,j,value in analytic_primitive_second_derivative(native,x).entries:extra_second[i,j]=value
        first=B[active].copy();second=C[active].copy();first[3]=.5*(first[3]+extra);second[3]=.5*(second[3]+extra_second)
        single=constrained_transverse_harmonic(x,mass,g,H,B[active],C[active]);collective=constrained_transverse_harmonic(x,mass,g,H,first,second)
        phi=.5*(tree.values(x)[active[3]]+dihedral(*primitive.atoms,x));values.append(phi)
        row=dict(source_index=k,single_H_ZPE_cm=single['ZPE_cm'],collective_ZPE_cm=collective['ZPE_cm'],collective_stationarity_change_cm=collective['quadratic_stationarity_energy_change_cm'],collective_maximum_force=collective['maximum_projected_mass_weighted_force_hartree']);rows.append(row)
    for row in rows:
        row['relative_collective_ZPE_cm']=row['collective_ZPE_cm']-rows[0]['collective_ZPE_cm'];row['relative_single_H_ZPE_cm']=row['single_H_ZPE_cm']-rows[0]['single_H_ZPE_cm']
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'result.json').write_text(json.dumps(dict(new_QM=0,rows=rows,collective_coordinate='local unwrapped average of both water dihedrals about the same heavy-atom axis',active_count=4,transverse_count=17),indent=2)+'\n')
    np.savez_compressed(a.output/'source.npz',q=z['q'],collective_angle=np.array(values),collective_ZPE_cm=np.array([r['collective_ZPE_cm'] for r in rows]),validation=z['validation'],reference=z['reference'])
    print(json.dumps(rows),flush=True)


if __name__=='__main__':main()
