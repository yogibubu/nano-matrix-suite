"""Scientific input invariants of the finite reference-only acquisition."""
import importlib.util
from pathlib import Path
import pytest

path = Path(__file__).parents[1]/'examples/indole_explicit_solvent/run_relaxed_pmm_references.py'
if not path.exists():
    path = Path(__file__).parents[1]/'code/run_relaxed_pmm_references.py'
spec = importlib.util.spec_from_file_location('reference_campaign_test', path)
campaign = importlib.util.module_from_spec(spec); spec.loader.exec_module(campaign)

SOURCE = ('%NProcShared=4\n%Mem=128GB\n%Chk=original.chk\n'
    '#p PBEPBE/Gen 5D 7F IOp(3/76=0800002000) '
    'TDA=(Singlets,NStates=8,Root=1,Conver=8) SCF=(Conver=10,MaxCycle=100) '
    'Int=UltraFine CPHF=(Grid=UltraFine) NoSymm\n\n'
    'fixed reference\n\n0 1\nHe 0 0 0\n\nHe 0\nS 1 1\n1 1\n****\n\n')


@pytest.mark.parametrize('pcm', [False, True])
def test_density_request_keeps_fixed_geometry_model_and_numerical_thresholds(pcm):
    text = campaign.make_input(SOURCE, '/saved/completed.chk', '/new/state.chk', 2, pcm=pcm)
    assert text.split('\n0 1\n',1)[1] == SOURCE.split('\n0 1\n',1)[1]+'\n'
    assert 'IOp(3/76=0800002000)' in text
    assert 'Conver=10,MaxCycle=100' in text and 'Conver=8' in text
    assert 'NStates=24,Root=2' in text
    assert 'Density=Current' in text and 'Guess=Read' in text
    assert 'Force' not in text and 'Opt' not in text and 'Freq' not in text
    assert ('NonEqSolv' in text) == pcm
    assert ('SCRF=(IEFPCM,Solvent=Water)' in text) == pcm
    assert '%OldChk=/saved/completed.chk' in text


def test_forbidden_model_and_unbudgeted_state_cannot_enter_the_campaign():
    with pytest.raises(ValueError):
        campaign.make_input(SOURCE.replace('0800002000','1000002000'), '/a','/b',1)
    with pytest.raises(ValueError):
        campaign.make_input(SOURCE, '/a','/b',25)
    assert campaign.ALLOWED == {'VAC','PCM','C001','C002','C003','C004','C005','C006'}
