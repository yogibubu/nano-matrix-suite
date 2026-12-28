"""Reconcile source ownership registries after an explicitly requested integration."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.audit.check_tool_registry import tool_files, development_scope
from tools.audit.check_schema_registry import declared_identifiers


def rebuild(root: Path) -> dict:
    path=root/'tools/tool_registry.json'
    registry=json.loads(path.read_text())
    actual={str(p.relative_to(root)):p for p in tool_files(root)}
    registry['tools']={name:row for name,row in registry['tools'].items() if name in actual}
    additions=[]
    for name,p in actual.items():
        if name in registry['tools']:
            continue
        scope=development_scope(name,registry)
        tree=ast.parse(p.read_text()) if p.suffix=='.py' else None
        purpose=ast.get_docstring(tree) if tree is not None else None
        if not purpose:
            purpose=p.stem.replace('_',' ')
        family='scripts' if name.startswith('scripts/') else p.relative_to(root/'tools').parts[0]
        if family not in registry['families']:
            raise ValueError(f'undeclared tool family {family}')
        row=dict(family=family,status='development' if scope else 'review',
                 purpose=purpose.split('\n')[0],responsibility='nano-MATRIX '+family)
        if scope:
            row['scope']=scope
        if name.startswith('tools/release/'):
            row['status']='maintained'
        registry['tools'][name]=row
        additions.append(name)
    path.write_text(json.dumps(registry,indent=2)+'\n')
    path=root/'docs/schemas/matrix.schema-registry.v1.json'
    schemas=json.loads(path.read_text())
    declared=declared_identifiers(root)
    tags={row['identifier']:row for row in schemas['internal_contract_tags'] if row['identifier'] in declared}
    source={}
    for package in ('matrix-architect','matrix-trinity','matrix-morpheus','matrix-rovib','matrix-neo'):
        for p in sorted((root/'packages'/package/'src').rglob('*.py')):
            for node in ast.walk(ast.parse(p.read_text())):
                if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in declared:
                    source.setdefault(node.value,[]).append(dict(path=str(p.relative_to(root)),line=node.lineno))
    classified={}
    for row in schemas.get('classified_contracts',[]):
        identifier=row['identifier']
        if identifier in declared and identifier not in tags:
            row={**row,'evidence':source[identifier]}
            row['owner_package']=row['evidence'][0]['path'].split('/')[1]
            # Cross-package consumers are not the producer's evidence.
            row['evidence']=[e for e in row['evidence'] if e['path'].split('/')[1]==row['owner_package']]
            classified[identifier]=row
    json_schemas={p.name[:-5] for p in (root/'docs/schemas').glob('matrix.*.v*.json') if p!=path}
    for identifier in sorted(declared-json_schemas-tags.keys()-classified.keys()):
        evidence=source[identifier]
        owner=evidence[0]['path'].split('/')[1]
        kind=('request' if 'request' in identifier or 'task.v' in identifier else
              'checkpoint' if 'checkpoint' in identifier else
              'serialized-model' if any(k in identifier for k in ('surface','field','model','coupling')) else 'numerical-result')
        classified[identifier]=dict(identifier=identifier,classification=kind,
            validation_status='producer-only',owner_package=owner,
            evidence=[e for e in evidence if e['path'].split('/')[1]==owner],
            reason='Versioned payload emitted or consumed by the recorded scientific owner. '
                   'Source classification alone does not establish independent payload validation.')
    schemas['internal_contract_tags']=list(tags.values())
    schemas['classified_contracts']=list(classified.values())
    path.write_text(json.dumps(schemas,indent=2)+'\n')
    return dict(tool_count=len(actual),new_tools=additions,classified_contracts=len(classified))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--write',action='store_true',required=True)
    args=parser.parse_args()
    print(json.dumps(rebuild(args.root),indent=2))
