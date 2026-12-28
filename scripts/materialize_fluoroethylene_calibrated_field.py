"""Write the selected, explicit quartic functional-completion DMS.

No fitted potential, reference force or existing field is changed. The D4
support is a model completion of one measured trace, not individually
determined fourth derivatives. Existing held-out points stay excluded.
"""
from pathlib import Path
from itertools import permutations
import argparse
import hashlib
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from fluoroethylene_field import SparsePolynomial
from fluoroethylene_reference import write_frozen


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();root=a.campaign.resolve()
    source=root/'field_curvilinear_fit_derivative_only.npz'
    receipt=root/'overtone_calibration_v2_curvilinear_fit_derivative_only_bath_model.json'
    model=json.loads(receipt.read_text());coefficient=np.array(model['correction_coefficients_D'])
    with np.load(source) as old:data={key:old[key] for key in old.files}
    fourth=np.zeros((3,)+(12,)*4);support=np.zeros((12,)*4,bool)
    for j in range(1,12):
        for ids in set(permutations((0,0,j,j))):fourth[(Ellipsis,)+ids]=4*coefficient;support[ids]=True
    data.update(dipole4_debye=fourth,dipole4_model_support=support,
        dipole4_support_definition=np.array('chosen completion of one finite overtone contrast; not individually measured D4 entries'),
        calibration_model_sha256=np.array(hashlib.sha256(receipt.read_bytes()).hexdigest()))
    label='curvilinear_fit_derivative_only_tracecal4';path=root/f'field_{label}.npz'
    if path.exists():raise ValueError('preserve existing explicit calibrated field')
    original=SparsePolynomial([data[f'dipole{i}_debye'] for i in range(4)])
    completed=SparsePolynomial([data[f'dipole{i}_debye'] for i in range(5)])
    q=np.random.default_rng(20261120).normal(size=(36,12))*.6
    expected=original(q)+(q[:,0]**2*np.sum(q[:,1:]**2,axis=1))[:,None]*coefficient
    error=float(np.max(abs(completed(q)-expected)))
    if error>1e-12:raise ValueError('explicit tensor/functional representation differs')
    np.savez_compressed(path,**data)
    report=dict(host=host,driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        field_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),original_field_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        calibration_model_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
        maximum_tensor_representation_error_D=error,force_tensors_unchanged=True,
        reference_dipole_and_J_unchanged=True,protocol='dvr-sparse-analytic-fit.v1',sample_budget=117,
        automatic_QM_enrichment=False,model_scope=__doc__,calibration_limitations=model['scope'])
    write_frozen(root/f'field_{label}_fit.json',report);print('EXPLICIT CALIBRATED FIELD',label,'identity error D',error,flush=True)


if __name__=='__main__':main()
