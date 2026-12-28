"""Native coefficient backend with the established coherent block projection.

Legacy archives are read only and numerically qualified before reuse. New
moments have a separate, kernel-hashed journal. No state or coefficient cutoff
is added by the backend switch.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json,multiprocessing,time
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_trinity.spectroscopic_inference import SelectedTransitionWorkspace
from matrix_trinity.native_resonant_property import NativeResonantProperty
import matrix_trinity.native_resonant_property as native_module

_NATIVE=None
_STATES=None


def initialize_native(result,field,prop,modal):
    global _NATIVE,_STATES
    threadpool_limits(limits=1)
    _NATIVE=NativeResonantProperty.from_gvpt2(result,field,prop,modalized=modal,maximum_work=1000000000)
    _STATES=np.asarray(result.states,int)


def native_task(keys):
    keys=np.asarray(keys,int);a=keys[:,0];b=keys[:,1]
    reverse=np.array([(int(_STATES[j].sum()),j)<(int(_STATES[i].sum()),i) for i,j in keys])
    source=np.where(reverse,b,a);target=np.where(reverse,a,b)
    values=_NATIVE.moments(_STATES[source],_STATES[target])
    values[reverse]=values[reverse].conj()
    return keys,values


class NativeSelectedTransitionWorkspace(SelectedTransitionWorkspace):
    def __init__(self,result,field,derivatives,*,modalized,cache_path,legacy_cache_path=None,workers=1):
        super().__init__(result,field,derivatives,modalized=modalized)
        self.identity.update(Path(native_module.__file__).read_bytes())
        self.identity.update(Path(__file__).read_bytes())
        self.digest=self.identity.hexdigest();self.path=Path(cache_path)
        self._journal=self.path.with_suffix(self.path.suffix+'.parts')
        self.workers=workers;self._native_pool=None;self.validation=None
        files=([self.path] if self.path.exists() else [])+sorted(self._journal.glob('part-????????????.npz'))
        for file in files:
            with np.load(file) as z:
                if str(z['identity'])!=self.digest:raise ValueError('native cache kernel or molecular model changed')
                self.bare.update({tuple(map(int,k)):v for k,v in zip(z['pairs'],z['orders'])})
        if not files and legacy_cache_path is not None:
            old=SelectedTransitionWorkspace(result,field,derivatives,modalized=modalized,cache_path=legacy_cache_path)
            if old.bare:
                keys=sorted(old.bare);rng=np.random.default_rng(20261026)
                # Include cold moments, random moments and the latest acquired
                # occupations; compare all complex perturbative orders.
                sample=list(dict.fromkeys(keys[:16]+[keys[i] for i in rng.choice(len(keys),min(96,len(keys)),replace=False)]+keys[-16:]))
                initialize_native(result,field,derivatives,modalized)
                _,actual=native_task(sample);expected=np.asarray([old.bare[k] for k in sample])
                error=float(np.max(abs(actual-expected)))
                if not np.allclose(actual,expected,rtol=2e-10,atol=2e-12):
                    raise ArithmeticError('legacy/native moment-order equivalence failed')
                self.bare.update(old.bare);self._pending_keys.update(old.bare);self._dirty=True
                self.validation=dict(legacy_pairs=len(old.bare),checked_pairs=len(sample),
                    maximum_absolute_order_error_au=error,legacy_identity=old.digest,native_identity=self.digest)
                self.path.with_suffix('.migration.json').write_text(json.dumps(self.validation,indent=2)+'\n')
                self.save()
        if workers==1:initialize_native(result,field,derivatives,modalized)

    def moments(self,pairs,*,columns=None,progress=None):
        if columns is not None:raise ValueError('native benchmark uses assigned endpoint columns')
        pairs=np.asarray(pairs)
        if pairs.ndim!=2 or pairs.shape[1]!=2 or pairs.dtype.kind not in 'iu' or np.any(pairs<0) or np.any(pairs>=len(self.result.states)):
            raise ValueError('valid integer endpoint pairs required')
        requested=set()
        for a,b in pairs:
            for i in self._column(a)[0]:
                for j in self._column(b)[0]:
                    key=min(int(i),int(j)),max(int(i),int(j))
                    if key not in self.bare:requested.add(key)
        keys=sorted(requested,key=lambda k:(min(sum(self.result.states[k[0]]),sum(self.result.states[k[1]])),k))
        jobs=[keys[i:i+256] for i in range(0,len(keys),256)];started=time.perf_counter()
        if self.workers>1 and jobs:
            if self._native_pool is None:
                self._native_pool=ProcessPoolExecutor(max_workers=self.workers,mp_context=multiprocessing.get_context('spawn'),
                    initializer=initialize_native,initargs=(self.result,self.field,self.derivatives,self._modalized))
            acquired=(f.result() for f in as_completed([self._native_pool.submit(native_task,job) for job in jobs]))
        else:acquired=map(native_task,jobs)
        try:
            for kk,values in acquired:
                for key,value in zip(kk,values):
                    key=tuple(map(int,key));self.bare[key]=value;self._pending_keys.add(key)
                self._dirty=True
                if time.perf_counter()-self._last_save>=2.:self.save()
                if progress is not None:progress(dict(acquired=len(self.bare)))
        finally:
            self.save();self.seconds+=time.perf_counter()-started
        return self._contract_blocks(pairs,self._column)

    def close(self):
        if self._native_pool is not None:self._native_pool.shutdown(wait=True,cancel_futures=True)
        super().close()
