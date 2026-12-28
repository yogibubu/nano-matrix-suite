"""Pyridine field factory for the existing KeyMaker/MIFUNE bridge."""
import inspect,json
from pathlib import Path
from fixed_indole_water import FixedIndoleWater
from fixed_pyridine_water import FixedPyridineWater
from keymaker_engine import QualifiedIndoleField
from prepare import sha

class QualifiedPyridineField(FixedPyridineWater,QualifiedIndoleField):
    pass

def build_engine(settings):
    import matrix_mifune.rigid as rigid
    import matrix_mifune.gpu as gpu
    import matrix_mifune.zaff_water as water
    import matrix_zaff.nonbonded as nonbonded
    from matrix_mifune import _mifune_native
    q=json.loads(Path(settings['qualification']).read_text());assert q['status']=='PASS'
    assert q['parameters_sha256']==sha(settings['parameters'])
    assert q['prepared_sha256']==sha(Path(settings['prepared'])/'prepared.json')
    for key,source in [('evaluator',FixedPyridineWater),('evaluator_base',FixedIndoleWater),('rigid',rigid),('gpu',gpu),('water',water),('nonbonded',nonbonded)]:assert q['source_sha256'][key]==sha(inspect.getsourcefile(source))
    assert q['source_sha256']['extension']==sha(_mifune_native.__file__)
    record=next(x for x in q['replicas'] if x['replica']==settings['replica']);assert record['status']=='PASS' and record['bitwise_stochastic_restart'] and record['water_count']==settings['water_count']
    assert settings['electrostatic_backend']==q['backend']
    return QualifiedPyridineField(json.loads(Path(settings['parameters']).read_text()),settings['axes_angstrom'],settings['water_count'],electrostatic_backend=q['backend'])
