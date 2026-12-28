"""Compare ephemeral and persistent screening workers on saved real pairs.

Uses the same immutable field and projector preparation as requalification.
Numerical work is restricted to the explicitly verified Oracle host.
"""
from pathlib import Path

source = Path(__file__).with_name('requalify_cascade.py').read_text()
marker = "        model = a.output/'model'; model.mkdir(exist_ok=True)"
benchmark = '''        from concurrent.futures import ThreadPoolExecutor
        with np.load(a.archive/'candidate_pairs.npz') as z:
            pairs=z['pairs']
        # Distinct nearby packets; no repeated-pair timing shortcut.
        first=min(1600000,max(0,len(pairs)-8192))
        packets=[pairs[first+k*2048:first+(k+1)*2048] for k in range(4)]
        even_resonance_numerators(provider,states,packets[0][:1],workers=1)
        measurements={}; results={}
        for name,batch,persistent in [('ephemeral',256,False),('persistent',64,True)]:
            times=[]; values=[]
            pool=ThreadPoolExecutor(max_workers=a.workers) if persistent else None
            try:
                for packet in packets:
                    t=time.perf_counter()
                    values.append(even_resonance_numerators(provider,states,packet,
                        workers=a.workers,batch_size=batch,executor=pool))
                    times.append(time.perf_counter()-t)
                    print(name,len(packet),times[-1],flush=True)
            finally:
                if pool is not None:pool.shutdown()
            measurements[name]=times;results[name]=np.concatenate(values)
        np.testing.assert_array_equal(results['ephemeral'],results['persistent'])
        atomic(a.output/'benchmark.json',dict(verified=True,host=socket.gethostname(),
            pairs=sum(map(len,packets)),workers=a.workers,times_seconds=measurements,
            speedup=sum(measurements['ephemeral'])/sum(measurements['persistent']),
            maximum_difference_au=float(np.max(np.abs(results['ephemeral']-results['persistent'])))))
        return
'''
if source.count(marker) != 1:
    raise RuntimeError('Unexpected preparation layout')
source=source.replace(marker,benchmark)
exec(compile(source,str(Path(__file__).with_name('requalify_cascade.py')),'exec'))
