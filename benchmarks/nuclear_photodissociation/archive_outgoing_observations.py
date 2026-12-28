"""Retain small outgoing observations while a restartable remote solve runs."""
import argparse,time
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
p.add_argument('--seconds',type=int,default=3600);p.add_argument('--interval',type=int,default=30);a=p.parse_args()
if a.seconds<1 or a.interval<1:p.error('Positive bounded observation interval required')
end=time.monotonic()+a.seconds;last=-1
while time.monotonic()<end:
 file=a.directory/'checkpoint.npz'
 if file.exists():
  with np.load(file) as q:
   degree=int(q['degree'])
   if degree!=last:
    keys=['identity','degree','response','source_response','relative_projection_change','relative_source_change']
    keys += [k for k in q.files if k.startswith(('response_moment_','source_moment_'))]
    data={k:q[k] for k in keys}
    np.savez_compressed(a.directory/f'observations_{degree:06d}.npz',**data)
    last=degree;print(degree,flush=True)
 if (a.directory/'outgoing_flux.json').exists():break
 time.sleep(a.interval)
