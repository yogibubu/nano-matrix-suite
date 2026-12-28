"""Finite long-range check of the public scalar PES on verified Mac Studio.

No DVR profile or electronic calculation is acquired. The analytic source is
evaluated at five fixed training radii and four independent validation radii,
for six fixed OH orientations, to inspect its existing inverse-power tail.
"""
from pathlib import Path
import ctypes
import hashlib
import json
import platform
import subprocess


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':
        raise SystemExit('verified Mac Studio required')
    root=Path(__file__).resolve().parents[2]
    import numpy as np
    job=root/'molecular'
    reference=json.loads((job/'input/reactant_asymptote.json').read_text())
    methanol=np.array(reference['methanol_xyz_A'])
    masses=np.array([12.,15.99491461957,*([1.00782503223]*4)])
    methanol-=np.average(methanol,axis=0,weights=masses)
    bond=reference['OH_bond_A']
    library=job/'runtime/energy.dylib'
    lib=ctypes.CDLL(str(library))
    energy=lib.matrix_ch5o2_energy
    energy.argtypes=[np.ctypeslib.ndpointer(dtype=np.float64,shape=(8,3),flags='F_CONTIGUOUS'),ctypes.POINTER(ctypes.c_double)]
    def evaluate(radius,direction):
        center=np.array([0.,0.,radius])
        oxygen=center-direction*bond*1.00782503223/(15.99491461957+1.00782503223)
        hydrogen=oxygen+bond*direction
        xyz=np.asfortranarray(np.vstack((methanol,oxygen,hydrogen)))
        result=ctypes.c_double();energy(xyz,ctypes.byref(result))
        return result.value
    directions=np.vstack((np.eye(3),-np.eye(3)))
    training=np.array([6.,8.,12.,20.,40.])
    validation=np.array([10.,16.,24.,32.])
    powers=np.array([3.,6.,8.])
    design=[];values=[]
    for orientation,direction in enumerate(directions):
        for radius in training:
            row=np.zeros(19);row[0]=1
            row[1+3*orientation:4+3*orientation]=(6/radius)**powers
            design.append(row);values.append(evaluate(radius,direction))
    coefficients,_,rank,_=np.linalg.lstsq(design,values,rcond=None)
    sampled=np.asarray(values).reshape(6,5)
    odd_rows=[]
    for axis in range(3):
        odd=(sampled[axis]-sampled[axis+3])/2*219474.6313705
        odd_rows.append(dict(axis=axis,odd_energy_cm=odd.tolist(),
                            R3_scaled_odd_cm_A3=(odd*training**3).tolist(),
                            R7_scaled_odd_cm_A7=(odd*training**7).tolist()))
    # Reuse the resident Gaussian reader and geometry alignment for the
    # already completed fragment calculations; no new electronic job.
    from matrix_gaussian import read_gaussian_fchk
    from matrix_chem.geometry_alignment import kabsch_rotation
    methanol_field=read_gaussian_fchk(job/'input/methanol.fchk')
    oh_field=read_gaussian_fchk(job/'input/OH.fchk')
    rotation=kabsch_rotation(methanol_field.cartesian_coordinates_bohr*.529177210903,methanol)
    dipole_a=methanol_field.dipole_moment_au@rotation
    dipole_b_norm=np.linalg.norm(oh_field.dipole_moment_au)
    tensor=np.eye(3)-3*np.outer([0.,0.,1.],[0.,0.,1.])
    for row in odd_rows:
        vector=np.eye(3)[row['axis']]*dipole_b_norm
        expected=float(dipole_a@tensor@vector*219474.6313705*.529177210903**3)
        row['expected_R3_from_completed_fragment_moments_cm_A3']=expected
        row['observed_40A_R3_fraction']=float(row['R3_scaled_odd_cm_A3'][-1]/expected)
    asymptote_consistent=all(abs(row['observed_40A_R3_fraction']-1)<.2 for row in odd_rows
                             if abs(row['expected_R3_from_completed_fragment_moments_cm_A3'])>1000)
    if rank != 19:
        raise RuntimeError('long-range diagnostic fit underdetermined')
    errors=[];rows=[]
    for orientation,direction in enumerate(directions):
        coefficient=coefficients[1+3*orientation:4+3*orientation]
        for radius in validation:
            observed=evaluate(radius,direction)
            predicted=coefficients[0]+((6/radius)**powers)@coefficient
            errors.append((predicted-observed)*219474.6313705)
        rows.append(dict(OH_direction=direction.tolist(),
            tail_coefficients_cm_angstrom_power=(coefficient*6**powers*219474.6313705).tolist(),
            R3_energy_at_6A_cm=float(coefficient[0]*219474.6313705)))
    report=dict(host=platform.node(),source='public scalar CH5O2_VBMM_2023, unaltered physical parameters',
        source_sha256=hashlib.sha256((job/'runtime/CH5O2_VBMM_2023.checked.f').read_bytes()).hexdigest(),
        library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
        powers=powers.tolist(),training_radii_A=training.tolist(),validation_radii_A=validation.tolist(),
        orientations=6,analytic_source_evaluations=54,new_DVR_observations=0,new_electronic_jobs=0,
        validation_maximum_error_cm=float(max(abs(np.array(errors)))),
        asymptotic_energy_hartree=float(coefficients[0]),rows=rows,
        antipodal_odd_tail=odd_rows,
        fragment_dipoles_au=dict(methanol_in_PES_frame=dipole_a.tolist(),OH_magnitude=float(dipole_b_norm)),
        dipole_asymptote_qualified=asymptote_consistent,
        fragment_moments_sha256={name:hashlib.sha256((job/'input'/f'{name}.fchk').read_bytes()).hexdigest()
                                for name in ('methanol','OH')},
        scope='Long-range source diagnostic only; six orientations do not qualify a full capture angular quadrature.')
    (root/'qualification/OH_CH3OH_capture_tail.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
