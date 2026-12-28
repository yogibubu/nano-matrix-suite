"""Attach saved native SCT--SCTST channels and reactant normalization.

No rate rescaling, electronic acquisition, transmission recomputation or
J decomposition of an already summed curve. Original rotor labels and the
saved coupled vibrational count are convolved by their native owners.
"""
import argparse,hashlib,json,pickle,socket
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('request','native-reference','channel-input','channel-spectra','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--channel-name',required=True);p.add_argument('--method',type=int,required=True)
    p.add_argument('--host',required=True);a=p.parse_args()
    if socket.getfqdn().lower()!=a.host.lower():raise ValueError('verified remote host required')
    from matrix_kinetics.master_equation.capture_matching import inherit_reactant_partition
    from matrix_kinetics.master_equation.xyzin import load_request
    from matrix_kinetics.master_equation.molecular_inputs import average_resolved_crp
    from matrix_rovib.resolved_statistics import convolve_resolved_rotation
    from reassemble_methanol_statistics import original_rotor_labels
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    old=json.loads(a.request.read_text());native=load_request(a.native_reference)
    req=inherit_reactant_partition(old,native,provenance=dict(native_request_sha256=sha(a.native_reference),
        source=str(a.native_reference),reactant_statistics='native complete SCT-SCTST measure'))
    packet=pickle.loads(a.channel_input.read_bytes());d=packet['data'];z=np.load(a.channel_spectra)
    if json.loads(str(z['extra_sector_labels'])):
        raise ValueError('this adapter requires the saved complete coupled vibrational count')
    if not 0<=a.method<len(z['cumulative_probability']):raise ValueError('missing native channel reference')
    w=req['wells'][0];e=np.asarray(w['energy_cm']);width=np.asarray(w['width_cm']);jj=np.asarray(w['J'])
    de=float(np.diff(z['energy_cm'][:2])[0]);n=int(np.ceil(max(e+width/2)/de))+2
    j=original_rotor_labels(d['rotation_weights']);keep=j<=jj.max()
    labels,curves=convolve_resolved_rotation(z['cumulative_probability'][a.method,:n],de,
        np.asarray(d['rotation_energy'])[keep],np.asarray(d['rotation_weights'])[keep],j[keep],maximum_bins=n)
    values=np.zeros_like(e)
    for label,row in zip(labels,curves):
        active=jj==label
        values[active]=average_resolved_crp(np.arange(len(row))*de,row,e[active],width[active],closed_below_support=True)
    selected=[v for v in req['product_channels'] if v['name']==a.channel_name]
    if len(selected)!=1:raise ValueError('one declared native product channel required')
    selected[0]['crp']=values.tolist()
    req['provenance'].update(barrier_reference=native['provenance']['barrier_reference'],
        native_channel_reference=dict(name=a.channel_name,label=packet['labels'][a.method],method_index=a.method,
            input_sha256=sha(a.channel_input),spectra_sha256=sha(a.channel_spectra),
            scalar_reaction_path_multiplier=1,rotor_labels='original complete per-level records'),
        entrance_normalization_policy='semiclassical rigid entrance flux with the native complete SCT-SCTST reactant partition; no factorized replacement')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    req['execution']['checkpoint_directory']=str(a.output.parent/'checkpoints')
    if a.output.exists():raise FileExistsError('preserve the previous molecular assembly')
    a.output.write_text(json.dumps(req,separators=(',',':'))+'\n')
    report=dict(native_reference=str(a.native_reference),selected_reference=packet['labels'][a.method],
        old_over_native_rate_normalization=np.exp(np.asarray(req['capture']['reactant_log_partition_per_cm3'])-
            old['capture']['reactant_log_partition_per_cm3']).tolist(),
        temperatures_K=req['temperatures_K'],output_sha256=sha(a.output),new_electronic_jobs=0)
    a.output.with_suffix('.audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
