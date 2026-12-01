"""Rigid-water population scoring through the shared solvent library."""
from concurrent.futures import ThreadPoolExecutor
from threading import local
import numpy as np


def evaluate_rigid_water_population(poses_bohr_radian, *, water_model='degauss-3p-exppe',
                                    solute_model=None, solute_coordinates_bohr=None,
                                    semiaxes_angstrom=None, workers=1):
    """Score translations/rotations without optimizing water internal geometry.

    Each worker owns its mutable pair/electrostatic state. ZAFF is an optional
    evaluator dependency; the solute may use an explicitly supplied ZAFF0 seed.
    """
    poses=np.asarray(poses_bohr_radian,dtype=float)
    if poses.ndim!=3 or poses.shape[-1]!=6 or not np.all(np.isfinite(poses)):
        raise ValueError('Population must have shape (ncandidate,nwater,6)')
    if isinstance(workers,bool) or int(workers)!=workers or workers<1:
        raise ValueError('Worker count must be a positive integer')
    state=local()
    def one(pose):
        if not hasattr(state,'runtime'):
            from matrix_zaff.rigid_water import RigidWaterMicrosolvation
            state.runtime=RigidWaterMicrosolvation(poses.shape[1],water_model=water_model,solute_model=solute_model,semiaxes_angstrom=semiaxes_angstrom)
        runtime=state.runtime
        waters=runtime.water.coordinates_from_poses(pose).reshape(-1,3)
        if runtime.solute_count:
            solute=np.asarray(solute_coordinates_bohr,dtype=float)
            if solute.shape!=(runtime.solute_count,3):raise ValueError('Solute coordinates are required')
            waters=np.vstack((solute,waters))
        return runtime.energy(waters)
    if workers==1:return np.array([one(pose) for pose in poses])
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        return np.array(list(pool.map(one,poses)))
