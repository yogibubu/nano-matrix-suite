"""Resume one interrupted fixed-geometry root job with its exact saved request."""
import argparse
import json
from pathlib import Path
from replay_molecular_roots import point
from two_molecular_reactions import host_identity


def resume(root, job_id):
    from matrix_core import sha256_file
    host_identity()
    request=json.loads((root/'root_replay_request.json').read_text())
    for name,digest in request['implementation_sha256'].items():
        if sha256_file(name)!=digest:
            raise ValueError('fixed root-replay implementation changed')
    job=next(j for j in request['jobs'] if j['id']==job_id)
    result=point((job,str(root),request['host'],2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('job_id')
    args=parser.parse_args();resume(args.root.resolve(),args.job_id)
