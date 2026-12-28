"""Bound intermediate cascade history while retaining restart dependencies."""
import json
from pathlib import Path
import re
import shutil


def prune_history(output, keep_recent=3, protected=()):
    """Remove superseded rounds only, under the caller's exclusive owner lock.

    Preserve recent generations, declared restart inputs, completed qualified
    cascades and any generation with an unreadable qualification receipt.
    Scientific inputs outside round directories are never candidates.
    """
    if keep_recent<2:
        raise ValueError('At least two recent generations must be retained')
    output=Path(output)
    rounds=sorted((p for p in output.iterdir() if re.fullmatch(r'round_\d+',p.name)
                   and p.is_dir() and not p.is_symlink()),
                  key=lambda p:int(p.name[6:]))
    dependencies=[location for p in protected if p is not None
                  for location in (Path(p).absolute(),Path(p).resolve())]
    removed=[]
    for directory in rounds[:-keep_recent]:
        locations=(directory.absolute(),directory.resolve())
        if any(p==base or base in p.parents for p in dependencies for base in locations):continue
        qualified=False
        for relative in ('cascade/status.json','cascade/verification.json'):
            path=directory/relative
            if not path.exists():continue
            try:
                value=json.loads(path.read_text())
                qualified|=bool(value.get('cascade_probabilities_qualified') or value.get('target_reached'))
            except (OSError,ValueError,AttributeError):qualified=True
        if qualified:continue
        # Save compact numerical receipts before removing obsolete large arrays.
        destination=output/'history_summaries'/directory.name
        destination.mkdir(parents=True,exist_ok=True)
        for relative in ('extension/support_validation.json','moments/refresh_validation.json',
                         'cascade/status.json','cascade/verification.json','cascade/required_support.json'):
            path=directory/relative
            if not path.exists():continue
            if path.stat().st_size>20*1024**2:
                raise ValueError('Large history receipt requires explicit inspection before pruning')
            target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
        shutil.rmtree(directory)
        removed.append(directory.name)
    return removed
