"""Assemble the existing O-H field with the corrected Stanton barrier."""
from pathlib import Path
import json
from molecular_barrier_controls import OH_barrier_shift, SCENARIO


def main():
    import argparse
    import os
    import subprocess
    import sys
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip() != 'Mac Studio di Vincenzo':
        raise RuntimeError('verified Mac Studio required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-oh', action='store_true', required=True)
    parser.parse_args()
    root = Path(os.environ['MATRIX_ME_RUN_ROOT'])
    job = root/'molecular/complete_rates_input'
    sys.path.insert(0,str(job/'runtime'))
    from acquire_oh_ch3oh_internal_fields import configure
    configure(job)
    row = OH_barrier_shift(job)
    folder = job/'output/rate_assembly/R2/IRC_transverse'/SCENARIO
    folder.mkdir(exist_ok=True)
    artifact = folder/'barrier_reference.json'
    if artifact.exists() and json.loads(artifact.read_text()) != row:
        raise ValueError('preserved O-H barrier reference changed')
    artifact.write_text(json.dumps(row,indent=2)+'\n')
    from assemble_oh_ch3oh_continuation import run
    run(job,'R2',8,2.5,3,row['applied_shift_cm'],SCENARIO)


if __name__ == '__main__':
    main()
