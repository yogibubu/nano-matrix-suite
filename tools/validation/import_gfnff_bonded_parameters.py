#!/usr/bin/env python3
"""Reproduce the packaged GFN-FF bonded tables from pinned upstream sources.

Only parses files: does not run molecular calculations or fit parameters.
Usage: python import_gfnff_bonded_parameters.py SOURCE_DIRECTORY OUTPUT_JSON
Source files: gfnff_param.f90, gfnff_ini.f90, gfnff_rab.f at the pinned commit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

COMMIT = '4b8c987066c7e9bd0c2b727ce026fb9a581c273a'


def extract(root):
    p = re.sub(r'!.*', '', (root/'gfnff_param.f90').read_text())
    tables = {}
    for name in ('bond_angewChem2020','angl_angewChem2020','angl2_angewChem2020','en','metal','group','rad'):
        m = re.search(r'::\s*'+name+r'\([^\n]*?\)\s*=\s*(\[|\(/)(.*?)(?:\]|/\))',p,re.S|re.I)
        values = re.findall(r'[-+]?\d+(?:\.\d*)?(?:[eEdD][-+]?\d+)?',re.sub(r'_wp|&','',m[2]))
        tables[name] = [float(v.lower().replace('d','e')) for v in values]
        if len(values) != 103: raise ValueError(f'{name}: expected 103 elements')
    r = (root/'gfnff_rab.f').read_text().split('end subroutine')[0]
    for name in ('en','r0','cnfak'):
        m = re.search(r'data '+name+r'\s*/(.*?)/',r,re.S|re.I)
        tables['rab_'+name] = [float(v.lower().replace('d','e')) for v in re.findall(r'[-+]?\d+\.\d*(?:[dDeE][-+]?\d+)?',m[1])]
        if len(tables['rab_'+name]) != 103: raise ValueError(f'{name}: expected 103 elements')
    sources = {n:{'url':f'https://raw.githubusercontent.com/grimme-lab/xtb/{COMMIT}/src/gfnff/{n}',
                 'sha256':hashlib.sha256((root/n).read_bytes()).hexdigest()}
               for n in ('gfnff_param.f90','gfnff_ini.f90','gfnff_rab.f')}
    # Reject another release even if it happens to contain 103-element arrays.
    expected = ('ea7c2b33db239b80ea472c3ae2042c8258e38b8a43e9cc88e19805276f993741',
                '0ad1e7865e9590bdf3b73f08ed117d445fd532d9f0c18c1fcff8eaf9f188de6d','24d842739316987c114a041bb55c1013b5be77ca2162c378abbb58b55aed79ad')
    for name, digest in zip(sources, expected):
        if digest and sources[name]['sha256'] != digest: raise ValueError(f'unexpected source bytes: {name}')
    return {'schema':'matrix.zaff.gfnff_bonded_source.v1','source_commit':COMMIT,
            'source_version':'xTB v6.8.0','license':'LGPL-3.0-or-later; Copyright 2019-2020 Stefan Grimme',
            'sources':sources,'tables':tables}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_directory',type=Path);parser.add_argument('output_json',type=Path)
    args=parser.parse_args()
    args.output_json.write_text(json.dumps(extract(args.source_directory),indent=2)+'\n')
