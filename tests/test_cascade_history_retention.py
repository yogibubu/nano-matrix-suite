"""Storage retention preserves restart inputs and completed scientific results."""
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from cascade_history_retention import prune_history


def generations(root,numbers):
    for number in numbers:
        p=root/f'round_{number:03d}'
        (p/'cascade').mkdir(parents=True)
        (p/'model.npz').write_bytes(b'preserved molecular array')
        (p/'cascade/status.json').write_text(json.dumps({'phase':'additional-support-required'}))


def test_retention_keeps_latest_restart_dependencies_and_small_receipts(tmp_path):
    generations(tmp_path,range(8))
    field=tmp_path/'field.npz';field.write_bytes(b'original field')
    pinned=tmp_path/'round_001/model.npz'
    removed=prune_history(tmp_path,3,[pinned,tmp_path/'round_003/cascade'])
    assert removed==['round_000','round_002','round_004']
    for k in (1,3,5,6,7):assert (tmp_path/f'round_{k:03d}/model.npz').read_bytes()==b'preserved molecular array'
    assert field.read_bytes()==b'original field'
    receipt=tmp_path/'history_summaries/round_000/cascade/status.json'
    assert json.loads(receipt.read_text())['phase']=='additional-support-required'
    assert prune_history(tmp_path,3,[pinned,tmp_path/'round_003/cascade'])==[]


@pytest.mark.parametrize('receipt',[{'target_reached':True},{'cascade_probabilities_qualified':True},'invalid JSON'])
def test_completed_results_and_unreadable_receipts_are_retained(tmp_path,receipt):
    generations(tmp_path,range(4))
    (tmp_path/'round_000/cascade/verification.json').write_text(
        json.dumps(receipt) if isinstance(receipt,dict) else receipt)
    assert prune_history(tmp_path)==[]
    assert (tmp_path/'round_000/model.npz').exists()


def test_history_symlinks_are_not_followed_and_numeric_order_is_used(tmp_path):
    output=tmp_path/'output';output.mkdir()
    outside=tmp_path/'outside';outside.mkdir();(outside/'data').write_bytes(b'keep')
    (output/'round_000').symlink_to(outside,target_is_directory=True)
    generations(output,[9,10,999,1000])
    assert prune_history(output,3)==['round_009']
    assert (outside/'data').read_bytes()==b'keep'
    with pytest.raises(ValueError,match='At least two'):prune_history(output,1)


def test_protected_symlink_path_is_retained_as_well_as_its_target(tmp_path):
    output=tmp_path/'output';output.mkdir()
    generations(output,range(4))
    target=tmp_path/'original.npz';target.write_bytes(b'original input')
    alias=output/'round_000/input.npz';alias.symlink_to(target)
    assert prune_history(output,3,[alias])==[]
    assert alias.read_bytes()==b'original input'
