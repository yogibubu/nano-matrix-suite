#!/usr/bin/env python3
"""Finite remote continuation: compare completed GDV controls through LINK/APOC."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_directory', type=Path)
    p.add_argument('--host', required=True)
    p.add_argument('--gdv', required=True)
    args = p.parse_args(); root = args.run_directory
    expected = sum(c['host'] == args.host for c in json.loads((root/'control_plan.json').read_text())['controls'])
    first_compared = False
    while True:
        text = (root/'controls'/'controls.log').read_text()
        count = text.count('Normal termination')
        if count and (not first_compared or count == expected):
            subprocess.run([sys.executable, str(Path(__file__).with_name('compare_gdv_pmm_controls.py')),
                            str(root), '--host', args.host, '--gdv', args.gdv], check=True)
            first_compared = True
        if count == expected:
            (root/'comparison_complete.json').write_text(json.dumps(dict(host=args.host, controls=count))+'\n')
            return
        if 'Error termination' in text:
            raise RuntimeError(f'{args.host}: native GDV terminated before all controls completed')
        time.sleep(20)


if __name__ == '__main__': main()
