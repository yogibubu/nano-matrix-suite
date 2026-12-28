"""Prepare a finite native Gaussian S0 VPT2 control without submitting it.

This is the acquisition side of the S0 anharmonic comparison, not a claim
that replacing harmonic frequencies reproduces all Wang--Zhu corrections.
The original saved checkpoint is immutable; only its private copy is used.
"""
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess


def prepare_ground_vpt2_control(request):
    from matrix_gaussian.anharmonic_selection import write_gaussian_select_anharmonic_input
    if request.get('schema')!='matrix.sati.ground_vpt2_control_request.v1':
        raise ValueError('identified S0 VPT2 acquisition request required')
    if socket.getfqdn()!=request['authorized_host']:
        raise RuntimeError('S0 VPT2 preparation requires its authorized compute host')
    launcher=Path(request['gaussian_launcher']).expanduser().resolve()
    metadata=json.loads(subprocess.check_output([str(launcher),'--installation'],text=True))
    if metadata['source_commit']!=request['runtime_source_commit']:
        raise RuntimeError('Gaussian runtime differs from the approved release')
    source=Path(request['source_checkpoint']);rawsha=hashlib.sha256(source.read_bytes()).hexdigest()
    if rawsha!=request['source_checkpoint_sha256']:
        raise ValueError('source S0 checkpoint fingerprint differs')
    count=request['mode_count']
    if isinstance(count,bool) or not isinstance(count,int) or count<1:
        raise ValueError('complete positive S0 mode count required')
    out=Path(request['output_directory']);out.mkdir(parents=True,exist_ok=True)
    identity=hashlib.sha256(json.dumps(request,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    receipt=out/'preparation.json'
    if receipt.exists():
        saved=json.loads(receipt.read_text())
        if saved['configuration_sha256']!=identity:
            raise ValueError('existing VPT2 preparation belongs to another request')
        if hashlib.sha256((out/'job.gjf').read_bytes()).hexdigest()!=saved['input_sha256']:
            raise ValueError('prepared VPT2 input was changed')
        return saved
    checkpoint=out/'S0_vpt2.chk'
    if checkpoint.exists():
        raise ValueError('unidentified existing VPT2 checkpoint; do not overwrite')
    shutil.copy2(source,checkpoint)
    deck=write_gaussian_select_anharmonic_input(out/'job.gjf',checkpoint=checkpoint.name,
        route=request['method_route'],active_mode_indices=list(range(1,count+1)),mode_count=count,
        processors=request['processors'],memory=request['memory'])
    result=dict(schema='matrix.sati.ground_vpt2_control_result.v1',status='INPUT_PREPARED_NOT_SUBMITTED',
        configuration_sha256=identity,input=str(deck),input_sha256=hashlib.sha256(deck.read_bytes()).hexdigest(),
        source_checkpoint=str(source),source_checkpoint_sha256=rawsha,private_checkpoint=str(checkpoint),
        mode_count=count,maximum_normal_displacements=2*count,reference_Hessian_points=1,
        runtime_source_commit=metadata['source_commit'],host=socket.getfqdn(),
        electronic_submissions=0,original_checkpoint_preserved=True)
    receipt.write_text(json.dumps(result,indent=2)+'\n')
    return result
