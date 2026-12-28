"""Run the approved denser construction design for one molecular case."""
import argparse
from pathlib import Path
import json
from two_molecular_reactions import host_identity


def run(name,root):
    host_identity()
    from prepare_capture_construction_split import prepare
    from resume_capture_physical_means import run_case as physical
    from finish_capture_physical_continuation import run_case as finish
    original=Path('/Users/vincenzobarone/CodexRuns/bane-generality-20261210')/name/'with_fixed_radial_scans'
    frozen=Path('/Users/vincenzobarone/CodexRuns/bane-radial-resolution-20261211')
    warm=Path('/Users/vincenzobarone/CodexRuns/bane-physical-continuation-20261211')/name
    source=root/'data'/name/'with_fixed_radial_scans'
    prepare(original,frozen/name/'selected_parent_field.json',source)
    case=root/'data'/(name+'.json')
    if not case.exists():case.symlink_to(original.parent.parent/(name+'.json'))
    physical(name,frozen,root,source_override=source,warm_start_directory=warm)
    design=json.loads((source/'construction_split.json').read_text())
    finish(name,root,Path('/Users/vincenzobarone/CodexRuns/bane-acquired-knots-20261211'),
        source_override=source,expected_control_count=design['control_count'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('name');p.add_argument('root',type=Path)
    a=p.parse_args();run(a.name,a.root.resolve())
