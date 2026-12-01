"""Recover phase-aligned QM transition moments in the existing fixed support."""
from pathlib import Path
import argparse,hashlib,json,sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
CODE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_gvpt2
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.gvpt2_rates import GVPT2RateReference,gvpt2_rate_reference


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--field',type=Path,required=True);p.add_argument('--dipole',type=Path,required=True)
    p.add_argument('--directory',type=Path,required=True);args=p.parse_args()
    old=GVPT2RateReference.load(args.directory/'reference.json')
    for source in (args.field,args.dipole):
        if old.provenance['source_sha256'][str(source)]!=hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError('source differs from frozen reference')
    a,d=np.load(args.field),np.load(args.dipole)
    w,c,q=(a[key] for key in ('frequencies_cm','cubic_cm','semidiagonal_quartic_cm'))
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q/CM_PER_HARTREE,
        np.diag(w/scale),np.zeros_like(c),np.zeros_like(q),0.,quartic_coverage='semidiagonal')
    start=perf_counter();cap=old.provenance['quantum_support']
    result=solve_sonic_gvpt2(field,max_quanta=cap,max_mode_quanta=cap,resonance_policy='gdv',martin_threshold_cm=1.)
    if not np.array_equal(result.states,old.occupations) or not np.allclose(result.energies_cm,old.energies_cm,atol=1e-10,rtol=0):
        raise ValueError('state support or assigned energies changed')
    reference,moments=gvpt2_rate_reference(result,field,
        SonicPropertyDerivatives(d['D1'],d['D2'],d['D3_repeated_model']),old.pairs,
        coordinate_id=old.coordinate_id,allowed=old.allowed,sectors=old.sectors,branches=old.branches,
        provenance=old.provenance,return_moments=True,canonical_phases=True)
    maximum=float(max(abs(reference.rates_s_inverse-old.rates_s_inverse)))
    if not np.allclose(reference.rates_s_inverse,old.rates_s_inverse,atol=1e-10,rtol=1e-10):
        raise ValueError('phase fixing changed physical rates')
    np.savez_compressed(args.directory/'phase_aligned_moments.npz',occupations=old.occupations,
        pairs=old.pairs,moments_au=moments)
    (args.directory/'phase_aligned_moments.json').write_text(json.dumps(dict(
        phase_convention='positive_assigned_bare_state_overlap',maximum_rate_change_s_inverse=maximum,
        source_sha256=old.provenance['source_sha256'],seconds=perf_counter()-start,
        scope='Fixed original support and reference; moments acquired without changing the energy/rate table'),indent=2)+'\n')
    print('Acquired',len(moments),'phase-aligned moments; maximum rate change',maximum,
          'seconds',round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):main()
