"""Measure pair-selection overhead on an existing journal, without contractions."""
import argparse
import json
from pathlib import Path
import socket
import time
import numpy as np
from verify_supported_journal import JournalSelection


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--compute-host',required=True)
    parser.add_argument('--files',type=int,default=16)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    if socket.gethostname()!=args.compute_host or args.compute_host!='oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    if min(args.files,args.repeats)<1:raise ValueError('Positive benchmark sizes required')
    report=json.loads((args.audit/'verification.json').read_text())
    context=json.loads((args.audit/'inputs.json').read_text())
    paths=sorted(Path(p) for p in context['files'] if Path(p).stem.startswith('part_') and Path(p).stem[5:].isdigit())
    lengths=[]
    for path in paths[:args.files]:
        with np.load(path) as data:lengths.append(len(data['pairs']))
    total=report['archive_pairs']
    original=np.arange(total,dtype=np.int64)
    selected=JournalSelection(total,0)
    old_times=[];new_times=[]
    for repetition in range(args.repeats):
        for mode,times in ((0,old_times),(1,new_times)):
            offset=0;count=0;started=time.perf_counter()
            for length in lengths:
                local=(original[(original>=offset)&(original<offset+length)]-offset
                    if mode==0 else selected.local(offset,length))
                count+=len(local);offset+=length
            times.append(time.perf_counter()-started)
            if count!=sum(lengths):raise ValueError('Different selected pair counts')
    offset=0
    for length in lengths:
        expected=original[(original>=offset)&(original<offset+length)]-offset
        np.testing.assert_array_equal(selected.local(offset,length),expected)
        offset+=length
    result=dict(host=socket.gethostname(),archive_pairs=total,archive_files=len(paths),
        measured_files=len(lengths),measured_pairs=sum(lengths),repeats=args.repeats,
        old_seconds=old_times,new_seconds=new_times,
        median_component_speedup=float(np.median(old_times)/np.median(new_times)),
        old_global_index_bytes=original.nbytes,new_global_index_bytes=0,
        exact_selected_rows=True,scope='Pair selection only; no total verification or cascade speedup claim')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
