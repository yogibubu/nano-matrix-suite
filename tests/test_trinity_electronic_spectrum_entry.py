"""The electronic spectrum is a registered TRINITY CLI/owner operation."""
import argparse
import json
import pytest


def test_registered_trinity_cli_routes_to_owner(tmp_path,monkeypatch):
    from matrix_cli.parsers.trinity import add_commands
    from matrix_cli.commands.trinity import dispatch
    import matrix_trinity
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command')
    add_commands(sub,root=tmp_path)
    request=tmp_path/'request.json';request.write_text('{"mode":"audit"}')
    out=tmp_path/'result.json';seen=[]
    def run(value):seen.append(value);return dict(complete=False,mode='audit',owner='TRINITY')
    monkeypatch.setattr(matrix_trinity,'run_electronic_spectrum',run)
    args=parser.parse_args(['trinity','electronic-spectrum',str(request),'--out',str(out)])
    assert dispatch(args,parser,tmp_path)==0
    assert seen==[{'mode':'audit'}] and json.loads(out.read_text())['owner']=='TRINITY'


def test_compute_host_mismatch_blocks_before_electronic_backend():
    from matrix_trinity.electronic_spectrum import run_electronic_spectrum
    with pytest.raises(RuntimeError,match='host identity'):
        run_electronic_spectrum(dict(schema='matrix.trinity.electronic_spectrum_request.v1',
                                    compute_host='not-the-current-host'))


def test_electronic_convergence_checks_absolute_strength_and_complex_response():
    import numpy as np
    from matrix_trinity.electronic_spectrum import compare_electronic_spectra
    e=np.linspace(1.,6.,201);alpha=1/(3.**2-(e+.1j)**2)
    settings=dict(working_residual=1e-5,verification_residual=1e-6,
                  observable_relative_tolerance=.001,peak_position_tolerance_eV=.025)
    assert compare_electronic_spectra(e,alpha*1.0001,alpha,settings)['stable']
    assert not compare_electronic_spectra(e,alpha*1.1,alpha,settings)['stable']
