"""Inspect existing methanol microscopic inputs before an E,J assembly.

No inverse transformation of J-summed data and no electronic evaluations.
"""
import argparse
import hashlib
import json
from pathlib import Path
from qualify_rigid_water import verify_host, save


def array_record(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as packet:
        shapes = {k: list(packet[k].shape) for k in packet.files}
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                arrays=shapes, explicit_J_axis=any(k in shapes for k in
                ('J', 'j', 'angular_momentum')))


def run(args):
    host = verify_host()
    base = args.molecular / 'output/master_equation'
    paths = {
        'radial_capture': base/'complete_capture/capture_de2.5.npz',
        'complex_density': base/'complete_complex_density/density_de5.npz',
        'CH_tight': args.tight/'methanol_CH_de2p5/statistical_spectra.npz',
        'OH_tight': args.tight/'methanol_OH_de2p5/statistical_spectra.npz',
    }
    records = {name: array_record(path) for name, path in paths.items()}
    requests = []
    for path in sorted(args.requests.glob('*.xyzin')):
        raw = next(line.split('=', 1)[1] for line in path.read_text().splitlines()
                   if line.startswith('REQUEST ='))
        request = json.loads(raw)
        requests.append(dict(path=str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            energy_reference=request['energy_reference'],
            channels=[v['name'] for v in request['product_channels']],
            wells=[dict(name=v['well'], grains=len(v['energy_cm']),
                        explicit_J_axis='J' in v) for v in request['wells']],
            capture_description=request['provenance'].get('capture'),
            temperatures_K=request['temperatures_K']))
    result = dict(host=host, microscopic_inputs=records, existing_requests=requests,
        new_electronic_jobs=0, source_surface_evaluations=0,
        ready_for_direct_EJ_replay=bool(requests) and
            all(r['explicit_J_axis'] for r in records.values()) and
            all(w['explicit_J_axis'] for r in requests for w in r['wells']),
        required_continuation=[
            'Preserve native angular block labels before rotational convolution.',
            'Couple fragment and orbital angular momenta; orbital L is not total J.',
            'Use one common energy reference and reactant partition for both products.',
            'Use supplied E,J collision parameters and check grain/J/domain convergence.',
            'Qualify the angular capture model independently of the prior radial model.'])
    save(args.output, result)
    print(json.dumps(dict(ready_for_direct_EJ_replay=result['ready_for_direct_EJ_replay'],
        channels=requests[0]['channels'] if requests else [],
        source_surface_evaluations=0)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('molecular', 'tight', 'requests', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    run(p.parse_args())
