"""Batch support searches from used moment endpoints, not every auxiliary state."""
from pathlib import Path
import numpy as np


def journal_roots(states,source_states,source_identity,journal):
    states=np.asarray(states);source_states=np.asarray(source_states)
    np.testing.assert_array_equal(states[:len(source_states)],source_states)
    used=states.sum(axis=1)<=1  # Global cold remainders may use these endpoints.
    files=sorted(p for p in (Path(journal)/'bare_parts').glob('part_*.npz') if p.stem[5:].isdigit())
    if not files:raise ValueError('An immutable moment journal is required for used roots')
    rows=0
    for path in files:
        with np.load(path) as z:
            if str(z['identity'])!=source_identity:raise ValueError('Journal reference identity differs')
            pairs=np.asarray(z['pairs'],np.int64)
            if pairs.ndim!=2 or pairs.shape[1]!=2 or np.any(pairs<0) or np.any(pairs>=len(source_states)):
                raise ValueError('Journal endpoint outside its source reference')
            used[pairs.ravel()]=True;rows+=len(pairs)
    return states[used],files,rows
