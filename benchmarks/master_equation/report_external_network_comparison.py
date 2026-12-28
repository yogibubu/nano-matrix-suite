"""Summarize fresh matched molecular solver timings and native rate tables."""
import argparse,json,re,socket,hashlib
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--host',required=True);a=p.parse_args()
    if socket.getfqdn().lower()!=a.host.lower():raise ValueError('verified remote compute host required')
    base=a.directory;folder=base/'performance_compact';report=json.loads((folder/'performance.json').read_text());rows=[]
    for item in report['rows']:
        match=re.search(r'snapshot_([0-9.]+)K_([0-9.]+)atm',item['snapshot']);t,pressure=map(float,match.groups());source=base.name if t==300 else f'{t:g}K'
        native=list((folder/f'mess_{source}_1').glob('*.out'))
        if len(native)!=1:raise ValueError('one unmodified native rate output required')
        tables={}
        for m in re.finditer(r'Temperature = (\S+) K    Pressure = (\S+) atm\n\n(.*?)(?=\n\n)',native[0].read_text(),re.S):
            lines=m[3].splitlines();names=lines[0].split()[1:];table={x.split()[0]:dict(zip(names,x.split()[1:]))for x in lines[1:]};tables[(float(m[1]),float(m[2]))]=table
        reference={n:float(tables[(t,pressure)]['REACS'][n])for n in ['1','2','AN','REACS']}
        ours=item['ours']['rates'];tumme=item['tumme']['rates'];values={'1':ours['stabilization_cm3_s'][0],'2':ours['stabilization_cm3_s'][1],'AN':ours['prompt_product_cm3_s']['AN'],'REACS':ours['loss_cm3_s']};tv={'1':tumme['stabilization_cm3_s'][0],'2':tumme['stabilization_cm3_s'][1],'AN':tumme['prompt_product_cm3_s']['AN'],'REACS':tumme['loss_cm3_s']}
        samples=[entry[2]for m in report['mess_repeats']if m['source']==source for entry in m['method_samples']if entry[:2]==[t,pressure]]
        rss=[m['peak_process_RSS_bytes']/1024**2 for m in report['mess_repeats']if m['source']==source]
        differences={n:abs(values[n]/reference[n]-1)for n in values}
        rows.append(dict(T=t,P=pressure,states=item['ours']['states'],ours_s=item['ours']['median_s'],MESS_s=float(np.median(samples)),TUMME_s=item['tumme']['median_s'],ours_peak_MiB=item['ours']['peak_process_RSS_bytes']/1024**2,MESS_peak_MiB=max(rss),TUMME_peak_MiB=item['tumme']['peak_process_RSS_bytes']/1024**2,relative_error=max(differences.values()),relative_channel_errors=differences,rates=values,reference_rates=reference,TUMME_rates=tv,TUMME_generator_relative_difference=item['tumme']['generator_relative_difference'],native_output_sha256=hashlib.sha256(native[0].read_bytes()).hexdigest()))
    rows.sort(key=lambda r:(r['T'],r['P']))
    output=dict(conditions=rows,maximum_shared_MESS_relative_difference=max(r['relative_error']for r in rows),maximum_TUMME_generator_difference=max(r['TUMME_generator_relative_difference']for r in rows),reference_sources_sha256=report['reference_sources_sha256'],threads=1,warmup_discarded=1,measured_repeats=5,scope=report['scope'],negative_TUMME_stabilization_conditions=[dict(T=r['T'],P=r['P'])for r in rows if any(r['TUMME_rates'][n]<0 for n in ['1','2'])])
    (folder/'summary.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output,indent=2))


if __name__=='__main__':main()
