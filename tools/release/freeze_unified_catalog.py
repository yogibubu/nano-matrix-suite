"""Freeze a union of existing KeyMaker contracts without changing scientific owners."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


def freeze(root: Path, atlas_version: int, catalog_version: int, source_atlases: tuple[Path, ...] = ()) -> dict:
    data = root / 'packages/matrix-core/src/matrix_core/data'
    sources = sorted(data.glob('calculation_protocol_atlas_v*.json'),
                     key=lambda p: int(re.search(r'_v(\d+)', p.name)[1]))
    sources = [p for p in sources if int(re.search(r'_v(\d+)', p.name)[1]) < atlas_version]
    if not sources:
        raise ValueError('existing calculation atlases are required')
    atlases = [json.loads(p.read_bytes()) for p in sources]
    records, directives = {}, {}
    for atlas in atlases:
        records.update({item['id']: item for item in atlas['protocols']})
        directives.update({item['id']: item for item in atlas['execution_directives']})
    for source in source_atlases:
        supplemental = json.loads(source.read_bytes())
        for item in supplemental["protocols"]:
            records.setdefault(item["id"], item)
        for item in supplemental["execution_directives"]:
            directives.setdefault(item["id"], item)
    manifests, routes, entries = [], {}, []
    library_hash = hashlib.sha256()
    for path in sorted((data / 'keymaker_protocols').glob('*.json')):
        raw = path.read_bytes()
        manifest = json.loads(raw)
        if manifest.get('status') == 'draft':
            continue
        manifests.append(manifest)
        library_hash.update(path.name.encode() + b'\0' + raw)
        entries.append(dict(protocol_id=manifest['protocol_id'], resource=path.name,
                            sha256=hashlib.sha256(raw).hexdigest()))
        for route in manifest['routes']:
            record = {**route, 'protocol': manifest['calculation_protocol']}
            key = (route['menu'], route['action'], json.dumps(route['option_equals'], sort_keys=True))
            if key in routes and routes[key] != record:
                raise ValueError(f'conflicting calculation owners for {key}')
            routes[key] = record
    used = {manifest['calculation_protocol'] for manifest in manifests}
    if used - records.keys():
        raise ValueError(f'missing calculation classes: {used-records.keys()}')
    atlas = {**atlases[-1], 'atlas_id': f'nano-matrix-calculation-protocols-v{atlas_version}',
             'manifest_version': f'{atlas_version}.0.0', 'protocols': list(records.values()),
             'keymaker_routes': list(routes.values()), 'execution_directives': list(directives.values())}
    atlas_path = data / f'calculation_protocol_atlas_v{atlas_version}.json'
    atlas_raw = (json.dumps(atlas, indent=2) + '\n').encode()
    atlas_sha = hashlib.sha256(atlas_raw).hexdigest()
    catalog = dict(schema='matrix.keymaker.protocol_catalog.v1',
                   catalog_id=f'nano-matrix-keymaker-protocols-v{catalog_version}',
                   manifest_version=f'{catalog_version}.0.0', library_sha256=library_hash.hexdigest(),
                   calculation_atlas=dict(atlas_id=atlas['atlas_id'], resource=atlas_path.name,
                                          sha256=atlas_sha, manifest_version=atlas['manifest_version']),
                   protocols=entries)
    catalog_path = data / f'keymaker_protocol_catalog_v{catalog_version}.json'
    catalog_raw = (json.dumps(catalog, indent=2) + '\n').encode()
    catalog_sha = hashlib.sha256(catalog_raw).hexdigest()
    for path, raw in [(atlas_path, atlas_raw), (catalog_path, catalog_raw)]:
        if path.exists() and path.read_bytes() != raw:
            raise ValueError(f'immutable resource already exists with different bytes: {path.name}')
        path.write_bytes(raw)
    path = data.parent / 'calculation_protocols.py'
    text = path.read_text()
    text = re.sub(r'nano-matrix-calculation-protocols-v\d+', atlas['atlas_id'], text)
    text = re.sub(r'CALCULATION_PROTOCOL_ATLAS_VERSION = "[^"]+"',
                  f'CALCULATION_PROTOCOL_ATLAS_VERSION = "{atlas_version}.0.0"', text)
    text = re.sub(r'(EXPECTED_CALCULATION_PROTOCOL_ATLAS_SHA256 = \(\s*)"[a-f0-9]+"',
                  lambda m: m[1]+f'"{atlas_sha}"', text)
    text = re.sub(r'calculation_protocol_atlas_v\d+\.json', atlas_path.name, text)
    path.write_text(text)
    path = data.parent / 'protocol_library.py'
    text = path.read_text()
    historical = sorted({json.loads(p.read_bytes())['library_sha256']
                         for p in data.glob('keymaker_protocol_catalog_v*.json')})
    text = re.sub(r'(EXPECTED_KEYMAKER_PROTOCOL_LIBRARY_SHA256 = \(\s*)"[a-f0-9]+"',
                  lambda m: m[1]+f'"{library_hash.hexdigest()}"', text)
    text = re.sub(r'EXPECTED_KEYMAKER_PROTOCOL_CATALOG_SHA256 = "[a-f0-9]+"',
                  f'EXPECTED_KEYMAKER_PROTOCOL_CATALOG_SHA256 = "{catalog_sha}"', text)
    text = re.sub(r'keymaker_protocol_catalog_v\d+\.json', catalog_path.name, text)
    marker='KNOWN_KEYMAKER_PROTOCOL_LIBRARY_SHA256S = frozenset({'
    text=text.replace(marker, marker+'\n'+''.join(f'    "{value}",\n' for value in historical),1)
    path.write_text(text)
    return dict(protocols=len(manifests), routes=len(routes), calculation_classes=len(records),
                atlas_sha256=atlas_sha, library_sha256=library_hash.hexdigest(), catalog_sha256=catalog_sha)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--atlas-version',type=int,required=True)
    parser.add_argument('--catalog-version',type=int,required=True)
    parser.add_argument("--source-atlas",type=Path,action="append",default=[])
    args=parser.parse_args()
    print(json.dumps(freeze(args.root,args.atlas_version,args.catalog_version,tuple(args.source_atlas)),indent=2))
