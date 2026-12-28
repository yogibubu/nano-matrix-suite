"""Immutable restart and propagation of the requalification command."""
import hashlib
from pathlib import Path
import socket
import subprocess
import sys
import json
import os

import numpy as np
import pytest


def test_virtual_projectors_change_native_archive_identity(tmp_path):
    from copy import copy
    from types import SimpleNamespace
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
    from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
    from native_selected_workspace import NativeSelectedTransitionWorkspace
    field=SonicVPT2Input(np.eye(2),np.zeros((2,)*3),np.zeros((2,)*4),
                        np.eye(2),np.zeros((2,)*3),np.zeros((2,)*4),0.)
    prop=SonicPropertyDerivatives(np.ones((3,2)),np.zeros((3,2,2)),np.zeros((3,2,2,2)))
    original=SimpleNamespace(states=((0,0),(1,0)),frequencies_cm=np.array([1000.,500.]),blocks=())
    partitioned=copy(original);partitioned.virtual_fermi_shifts=np.array([[1,-2],[-1,2]])
    partitioned.virtual_fermi_zero_cm=.01
    zero_projector=copy(original);zero_projector.direct_resonance_states=(((1,0),(0,2)),)
    declared_profile=copy(original);declared_profile.diagnostics={'effective_operator_profile':dict(resonance_policy='gdv')}
    digests=[]
    for k,result in enumerate((original,partitioned,zero_projector,partitioned,declared_profile)):
        workspace=NativeSelectedTransitionWorkspace(result,field,prop,modalized=None,
            cache_path=tmp_path/f'{k}.npz',workers=2)
        digests.append(workspace.digest)
    assert len(set(digests[:3]))==3
    assert digests[1]==digests[3]
    assert len({digests[k] for k in (0,1,2,4)})==4


@pytest.mark.skipif(socket.gethostname() != 'oracle.sns.it', reason='Numerical workflow runs on Oracle only')
@pytest.mark.parametrize('packed', [False, True])
def test_saved_inventory_requalified_and_resumed(tmp_path, packed):
    root = Path(__file__).resolve().parents[1]
    case=tmp_path/'case';model=tmp_path/'model';archive=tmp_path/'archive';output=tmp_path/'new'
    for p in (case,model,archive):p.mkdir()
    w=np.array([900.,3100.]);states=np.array([[0,0],[0,1],[1,0],[2,0],[3,0]],np.int64)
    energy=states@w;identity='immutable-harmonic-control'
    c=np.zeros((2,)*3);q=np.zeros((2,)*4)
    np.savez_compressed(case/'field.npz',frequencies_cm=w,cubic_cm=c,semidiagonal_quartic_cm=q)
    d1=np.array([[.1,.2],[0,0],[0,0]])
    np.savez_compressed(case/'dipole.npz',D1=d1,D2=np.zeros((3,2,2)),D3_repeated_model=np.zeros((3,2,2,2)))
    np.savez_compressed(model/'reference.npz',identity=identity,states=states,frequencies_cm=w,
        energies_cm=energy,deperturbed_cm=energy,zero_point_cm=w.sum()/2,block_count=0)
    initial=np.zeros(len(states));initial[1]=1.
    np.savez_compressed(model/'preparation.npz',identity=identity,initial_population=initial,
                        frequency_edges_cm=np.arange(0,3601,10),energies_cm=energy)
    pairs=np.array([(i,j) for i in range(len(states)) for j in range(i,len(states))],np.int64)
    orders=np.zeros((len(pairs),3,6),complex)
    for k,(i,j) in enumerate(pairs):
        delta=states[j]-states[i]
        if abs(delta).sum()==1:
            mode=np.flatnonzero(delta)[0]
            value=d1[:,mode]*np.sqrt(max(states[i,mode],states[j,mode])/2)
            orders[k,0]=np.r_[value,value]
    if packed:
        np.savez_compressed(archive/'bare_properties.npz',identity=identity,pairs=pairs,amplitudes_au=orders.sum(1))
    else:
        (archive/'bare_parts').mkdir()
        np.savez_compressed(archive/'bare_parts/part_00000000.npz',identity=identity,pairs=pairs,orders=orders)
    original={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob('*.npz')}
    command=[sys.executable,os.environ.get('REQUALIFICATION_COMMAND',str(root/'benchmarks/mode_blocks/requalify_cascade.py')),
             '--case',str(case),'--model',str(model),'--archive',str(archive),'--output',str(output),
             '--compute-host','oracle.sns.it','--workers','1','--target','.005']
    for repeat in range(2):
        result=subprocess.run(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        assert result.returncode==0,result.stdout[-8000:]
        status=json.loads((output/'status.json').read_text())
        assert status['phase']=='complete' and status['verified']
        check=json.loads((output/'cascade/verification.json').read_text())
        assert max(check['unresolved_probability'])<.005
        assert max(s['unresolved_energy_fraction'] for s in check['summary'])<.005
        for path,digest in original.items():assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    with np.load(output/'model/preparation.npz') as z:np.testing.assert_array_equal(z['initial_population'],initial)
