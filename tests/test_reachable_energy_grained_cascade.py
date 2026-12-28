from pathlib import Path
import sys,json,platform
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from benchmark_energy_grained_cascade import main


def test_energy_closed_acquisition_preserves_explicit_cooling(tmp_path,monkeypatch):
    field=tmp_path/'field.npz';dipole=tmp_path/'dipole.npz'
    np.savez(field,frequencies_cm=[100.,180.],cubic_cm=np.zeros((2,)*3),semidiagonal_quartic_cm=np.zeros((2,)*4),quartic_coverage='complete')
    np.savez(dipole,D1=np.array([[1.,.5],[0.,0.],[0.,0.]]),D2=np.zeros((3,2,2)),D3_repeated_model=np.zeros((3,2,2,2)))
    for name,extra in [('full',[]),('reachable',['--reachable-only'])]:
        args=['benchmark','--field',str(field),'--dipole',str(dipole),'--output',str(tmp_path/name),
            '--energy-window-cm','190','210','--harmonic-cutoff-cm','400','--quanta','2','--maximum-states','10',
            '--backend','native','--workers','1','--source-batch-size','2','--grain-widths-cm','25','--compute-host',platform.node()]+extra
        monkeypatch.setattr(sys,'argv',args);main()
    full=json.loads((tmp_path/'full/report.json').read_text());small=json.loads((tmp_path/'reachable/report.json').read_text())
    assert small['states']<full['states']==small['full_polyad_support_states']
    for f,s in zip(full['comparisons'],small['comparisons']):
        np.testing.assert_allclose(f['explicit']['cooling_time_90_s'],s['explicit']['cooling_time_90_s'],rtol=1e-8)
    with np.load(tmp_path/'full/spectra_190_210.npz') as f,np.load(tmp_path/'reachable/spectra_190_210.npz') as s:
        np.testing.assert_allclose(f['M+E_explicit_photon_density'],s['M+E_explicit_photon_density'],rtol=1e-12,atol=1e-14)
