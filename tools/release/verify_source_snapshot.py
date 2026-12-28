"""Bind every build and qualification to the same portable source-file snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

FAMILIES=('packages','tools','scripts','protocols','config','tests',
          'examples','engines','validation','benchmarks','data',
          'docs/schemas','docs/protocols')
IGNORED={'__pycache__','dist','.pytest_cache','.ruff_cache'}
BINARY_SUFFIXES={'.so','.pyd','.dylib','.pyc','.pyo','.o','.a'}


def files(root: Path) -> dict[str,str]:
    root=root.resolve()
    result={}
    candidates=[root/'VERSION',root/'pyproject.toml']
    for family in FAMILIES:
        candidates.extend(p for p in (root/family).rglob('*') if p.is_file())
    for path in sorted(candidates):
        relative=path.relative_to(root)
        if ('build' in relative.parts and relative.parts[:2] != ('tools', 'build')) or any(
            part in IGNORED or part.endswith('.egg-info') for part in relative.parts
        ):
            continue
        if path.suffix in BINARY_SUFFIXES or path.name=='.DS_Store':
            continue
        if path.is_symlink() and not path.resolve().is_relative_to(root):
            raise ValueError(f'source symlink escapes the snapshot: {relative}')
        result[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
    if not result:
        raise ValueError('source snapshot is empty')
    return result


def snapshot(root: Path) -> dict:
    records=files(root)
    digest=hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(schema='matrix.source_snapshot.v1',version=(root/'VERSION').read_text().strip(),
                source_sha256=digest,files=records)


def verify(root: Path, expected: dict) -> dict:
    if expected.get('schema')!='matrix.source_snapshot.v1':
        raise ValueError('unsupported source snapshot')
    current=snapshot(root)
    old,new=expected['files'],current['files']
    report=dict(schema='matrix.source_snapshot_check.v1',source_sha256=current['source_sha256'],
                missing=sorted(old.keys()-new.keys()),extra=sorted(new.keys()-old.keys()),
                different=sorted(name for name in old.keys()&new.keys() if old[name]!=new[name]))
    report['passed']=not any(report[k] for k in ('missing','extra','different')) and current['source_sha256']==expected['source_sha256']
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write',type=Path)
    mode.add_argument('--verify',type=Path)
    args=parser.parse_args()
    if args.write:
        record=snapshot(args.root)
        args.write.parent.mkdir(parents=True,exist_ok=True)
        args.write.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
        print(json.dumps({k:v for k,v in record.items() if k!='files'}))
    else:
        report=verify(args.root,json.loads(args.verify.read_text()))
        print(json.dumps(report,indent=2))
        raise SystemExit(0 if report['passed'] else 1)
