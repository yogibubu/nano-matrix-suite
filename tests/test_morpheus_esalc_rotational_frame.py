"""ESALC realization and a checkpoint use one frozen molecular frame."""
from dataclasses import replace
from pathlib import Path

import numpy as np

from matrix_morpheus.contracts import SemiexperimentalFitRequest
from matrix_morpheus.fit import fit_semiexperimental_geometry
from matrix_morpheus.io import read_observations


def test_h2co_esalc_is_invariant_to_orientation_and_restart(tmp_path):
    example=Path(__file__).resolve().parents[1]/'packages/matrix-morpheus/examples/gaussian_exchange/H2CO'
    request=SemiexperimentalFitRequest(initial_geometry=example/'DPCS3.xyz',
        observations=read_observations(example/'observations.csv'), observable='moments',
        rotational_components='AC', coordinate_model='gic', robust_loss='none')
    checkpoint=tmp_path/'checkpoint.json'
    first=fit_semiexperimental_geometry(request,max_iter=40,checkpoint=checkpoint,outdir=tmp_path/'first')
    # Proper rotation plus translation; no change in molecular information.
    raw=np.array([[float(v) for v in line.split()[1:]]
        for line in (example/'DPCS3.xyz').read_text().splitlines()[2:]])
    rotated=raw@np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])+[2.,-3.,1.]
    path=tmp_path/'rotated.xyz'
    path.write_text('4\nrotated reference\n'+'\n'.join(atom+' '+' '.join(f'{v:.14f}' for v in row)
        for atom,row in zip(('C','O','H','H'),rotated))+'\n')
    second=fit_semiexperimental_geometry(replace(request,initial_geometry=path),max_iter=40,outdir=tmp_path/'rotated')
    restarted=fit_semiexperimental_geometry(request,max_iter=40,restart=checkpoint,outdir=tmp_path/'restart')
    control=fit_semiexperimental_geometry(replace(request,coordinate_model='cartesian_symmetry'),max_iter=40,outdir=tmp_path/'control')
    def distances(result):
        xyz=np.asarray(result.final_coordinates_angstrom)
        return np.linalg.norm(xyz[:,None]-xyz[None,:],axis=2)
    for result in (first,second,restarted,control):
        assert result.diagnostics.planar
        assert result.diagnostics.n_optimized_parameters == 3
        assert result.diagnostics.rank == 3
        np.testing.assert_allclose(distances(result),distances(first),rtol=0,atol=2e-7)
        np.testing.assert_allclose(result.diagnostics.objective,first.diagnostics.objective,rtol=2e-5)
