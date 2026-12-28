"""Keep numerical coefficient budgets distinct in resumed cascade archives."""
import inspect
import json
from pathlib import Path
import numpy as np
from matrix_trinity.coherent_state_support import compact_root_columns
from requalify_cascade import atomic,sha


def configure_support(output,tolerance,*,create=True):
    if not np.isfinite(tolerance) or not 0<=tolerance<1:raise ValueError('Finite coefficient norm tolerance in [0,1) required')
    path=Path(output)/'coefficient_support.json'
    record=dict(coefficient_norm_tolerance=float(tolerance),
        implementation_sha256=sha(Path(inspect.getfile(compact_root_columns))),
        scope='Numerical coherent coefficient support; energies, preparation and molecular operators unchanged')
    if path.exists():
        if json.loads(path.read_text())!=record:raise ValueError('Coefficient support budget or implementation changed')
    elif create:atomic(path,record)
    elif tolerance:raise ValueError('Missing numerical coefficient support provenance')
    else:return None
    return path
