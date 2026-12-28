#!/usr/bin/env python3
"""Export existing native LINK/GDV references to the APOC-PMM contract."""
import argparse
from pathlib import Path
import json
import re
import numpy as np
from matrix_link.electronic_pmm import export_gdv_pmm_reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('checkpoint_directory', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--gdv', required=True)
    args = p.parse_args()
    reports = []
    for section in args.input.read_text().split('--Link1--'):
        checkpoint = re.search(r'^%Chk=(.+)$', section, re.M | re.I).group(1).strip()
        tag = Path(checkpoint).stem
        if tag == 'vacuum_MD':
            continue
        lines = section.split('\n0 1\n', 1)[1].splitlines()
        pos = 17
        while not lines[pos].strip(): pos += 1
        rows = []
        while lines[pos].strip():
            rows.append(list(map(float, lines[pos].split()))); pos += 1
        pc = np.asarray(rows)
        ref, report = export_gdv_pmm_reference(args.checkpoint_directory/checkpoint,
            args.output/tag, pc[:, 3], pc[:, :3]/0.529177210903, gdv_executable=args.gdv)
        reports.append(dict(cluster=tag, **report))
        print(json.dumps(reports[-1]), flush=True)
    (args.output/'export_reports.json').write_text(json.dumps(reports, indent=2)+'\n')


if __name__ == '__main__':
    main()
