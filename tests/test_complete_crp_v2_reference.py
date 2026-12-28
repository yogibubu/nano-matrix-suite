"""Compare revision-two assembly with byte-verified frozen v1 sector inputs."""
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest
from test_complete_crp import request

REFERENCE=Path(__file__).parent/'reference/complete_crp_v1'


def frozen_assembler():
    lock=json.loads((REFERENCE/'implementation-lock.json').read_text())
    def checked(path,name):
        raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==lock['modules'][name]
        return raw
    inputs=types.ModuleType('matrix_kinetics.master_equation._frozen_crp_inputs_v1')
    inputs.__package__='matrix_kinetics.master_equation'
    sys.modules[inputs.__name__]=inputs
    exec(compile(checked(REFERENCE/'molecular_inputs.py',
                         'matrix_kinetics.master_equation.molecular_inputs'),
                 str(REFERENCE/'molecular_inputs.py'),'exec'),inputs.__dict__)
    reference=types.ModuleType('matrix_kinetics._frozen_crp_assembly_v1')
    reference.__package__='matrix_kinetics'
    exec(compile(checked(REFERENCE/'assembly.py','matrix_kinetics.complete_crp'),
                 str(REFERENCE/'assembly.py'),'exec'),reference.__dict__)
    reference.MicrocanonicalFlux=inputs.MicrocanonicalFlux
    reference.ResolvedMicrocanonicalFlux=inputs.ResolvedMicrocanonicalFlux
    def verify_assembly_dependencies():
        # These are the shared numerical owners actually called by assembly.
        # Rotor generation and occupation sampling are upstream of this test.
        for name in ('matrix_kinetics.advanced_tunneling', 'matrix_kinetics.rates',
                     'matrix_rovib.statistical_convolution'):
            module=importlib.import_module(name)
            checked(Path(module.__file__),name)
        checked(REFERENCE/'assembly.py','matrix_kinetics.complete_crp')
        checked(REFERENCE/'molecular_inputs.py',
                'matrix_kinetics.master_equation.molecular_inputs')
        return lock
    # The frozen verifier is replaced by the reference loader's explicit
    # byte checks because its v1 manifest is archived, outside active dispatch.
    # The production v2 verifier remains untouched and is independently tested.
    reference.verify_complete_crp_lock=verify_assembly_dependencies
    return reference.assemble_complete_crp


@pytest.mark.parametrize('origin_shift',[-125.,0.,80.])
@pytest.mark.parametrize('path_degeneracy',[1,2,4])
def test_v2_preserves_frozen_v1_crp_and_rates(origin_shift,path_degeneracy):
    from matrix_kinetics.complete_crp import assemble_complete_crp
    from matrix_kinetics.advanced_tunneling import HC_OVER_KB_CM_K
    r=request()
    r['validation']['independent_rates']=(np.asarray(r['validation']['independent_rates'])*path_degeneracy/2).tolist()
    r['path_degeneracy']=path_degeneracy
    r['sam']['energy_cm']=(np.asarray(r['sam']['energy_cm'])+origin_shift).tolist()
    r['sam']['physical_open_threshold_cm']+=origin_shift
    r['validation']['log_reactant_partition']=(np.asarray(r['validation']['log_reactant_partition'])-
        HC_OVER_KB_CM_K*origin_shift/np.asarray(r['validation']['temperatures_K'])).tolist()
    old=frozen_assembler()(deepcopy(r))
    new=assemble_complete_crp(deepcopy(r))
    for key in ('energy_cm','j','crp','canonical_rates'):
        np.testing.assert_array_equal(new[key],old[key])
    assert new['request_sha256']==old['request_sha256']
    assert new['qualified'] and old['qualified']


def test_v1_protocol_and_lock_remain_byte_identical():
    from importlib import resources
    root=resources.files('matrix_core').joinpath('data')
    archive=json.loads(root.joinpath('keymaker_archives_v1.json').read_bytes())['protocols'][0]
    raw=root.joinpath(archive['resource']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==archive['sha256']
    assert archive['superseded_by']=='kinetics-complete-crp.v2'
    assert root.joinpath('complete_crp_v1.lock.json').read_bytes()==(REFERENCE/'implementation-lock.json').read_bytes()
