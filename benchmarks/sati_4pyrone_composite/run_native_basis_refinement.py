#!/usr/bin/env python3
"""Advance an acquired S0 mode control by one occupation without new PES points."""
import argparse
import json
from pathlib import Path

from threadpoolctl import threadpool_limits
from run_native_mode_increment import run_control


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-campaign',type=Path,required=True)
    parser.add_argument('--controls-root',type=Path,required=True)
    parser.add_argument('--state',choices=['S0'],required=True)
    parser.add_argument('--extra-mode',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--samples-per-replica',type=int,default=64)
    parser.add_argument('--resume-acquisition-from',type=Path,required=True)
    args=parser.parse_args()
    source=json.loads((args.resume_acquisition_from/'result.json').read_text())
    if (not source.get('completed') or source['state']!=args.state
            or source['extra_mode_1based']!=args.extra_mode):
        raise ValueError('A completed control of the identical state and mode is required')
    cap=max(source['extra_occupation_caps'])+1
    run_control(args,maximum_extra_quanta=cap)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
