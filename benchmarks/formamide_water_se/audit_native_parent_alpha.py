"""Whole-field native/Cartesian parent alpha closure before isotope replay."""
from pathlib import Path
import os,sys,json,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from matrix_dvr.rotational_metric_curvature import eckart_rotational_metric_second
from matrix_trinity.saddle_rovibrational import alpha_from_coordinate_metric
from matrix_trinity.adiabatic_rotation_partition import retained_alpha_tensor


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote whole-field contraction only')
    root=ROOT/'physical_mean_bath';canonical=np.load(root/'full_minimum_reference_eckart.npz');chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()));path=chart.path;order=np.array(json.loads((root/'coordinates.json').read_text())['bath_order']);ids=np.r_[np.arange(4),4+np.array([np.flatnonzero(path.bath_indices==k)[0] for k in order])]
    raw=path.cartesian_jet(np.zeros(4));source=np.load(ROOT/'analytic_4D/native_source.npz');mass=source['masses_amu'];jet=base.mass_eckart_cartesian_jet(raw['geometry_A'],source['reference_A'],mass,raw['tangent'][:,ids].reshape(9,3,21),raw['second'][:,ids[:,None],ids[None,:]].reshape(9,3,21,21))
    x=jet['coordinates_angstrom'];D=jet['tangents'];DD=jet['second_derivatives'];metric=base.cartesian_internal_rotation_metric(x,mass,D,DD);R2=eckart_rotational_metric_second(x,mass,D,DD)['rotational_second_cm']
    native=alpha_from_coordinate_metric(canonical['reference_H_full'],canonical['reference_C_full'],metric['kinetic_cm'],metric['kinetic_first_cm'],R2);retained=retained_alpha_tensor(native,tuple(np.flatnonzero(native['frequencies_cm']<0)))
    reference=np.load(root/'partition.npz')['full_retained_tensor_MHz'];error=float(abs(retained-reference).max())
    result=dict(native_retained_tensor_MHz=retained.tolist(),Cartesian_retained_tensor_MHz=reference.tolist(),maximum_difference_MHz=error,full_field_modes=21,field_modes_removed=False,new_QM=0)
    base.save(root/'native_parent_alpha_audit.json',result);print(json.dumps(result),flush=True)
    if error>.001:raise ValueError('Native/Cartesian alpha contraction is not invariant')


if __name__=='__main__':main()
