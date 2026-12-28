"""Content-bound timing records for equivalent electronic contractions."""
from pathlib import Path
import hashlib
import json
import os
import platform

import numpy as np


def contraction_profile(mean_field,directory):
    import pyscf
    from pyscf import lib
    from matrix_numerics import native
    from .tda_operator import _reference_signature
    if mean_field.grids.coords is None:mean_field.grids.build(with_non0tab=True)
    files=(Path(__file__).with_name('df_tda.py'),Path(__file__).with_name('mo_xc.py'),Path(native.__file__))
    context=dict(schema='matrix.pyscf.contraction_profile.v1',
        reference_signature=_reference_signature(mean_field),pyscf_version=pyscf.__version__,
        numpy_version=np.__version__,threads=lib.num_threads(),host=platform.node(),
        machine=platform.machine(),system=platform.system(),
        blas_core=os.environ.get('OPENBLAS_CORETYPE',''),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    key=hashlib.sha256(json.dumps(context,sort_keys=True).encode()).hexdigest()
    path=Path(directory)/'contraction-choice'/key/'profile.json'
    previous=None
    if path.exists():
        record=json.loads(path.read_text());previous=record['diagnostics']
        if (record['context']!=context or previous.get('schema')!='matrix.native.calibrated_action.v1'
                or previous.get('selected') not in ('reference','candidate')
                or previous['selected']=='candidate' and
                   (not previous['agreement_passed'] or previous['relative_error']>1e-10)):
            raise ValueError('The contraction timing record is not qualified for this reference')
        previous=dict(previous,reused_calibration=True)
    return path,context,previous


def save_contraction_profile(path,context,diagnostics):
    from .df_tda import _atomic_json
    try:
        path.parent.mkdir(parents=True,exist_ok=True)
        _atomic_json(path,dict(context=context,diagnostics=diagnostics))
    except OSError:
        # Failure to persist optional timing data cannot alter the chosen action.
        return
