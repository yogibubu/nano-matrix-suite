"""Probe local SCTST action/bath domains before thermal rate qualification."""
import json,time
import numpy as np
from qualify_pas_h2co import (
    CM_KCAL,
    FieldProvider,
    FormaldehydeSurface,
    MASSES,
    REPORT,
    canonical_sctst_flux,
    metric_jet,
    modes,
    normal_form,
    saddle_definition,
    serial,
    states,
)


def run():
    pes=FormaldehydeSurface();old=json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    xyz=np.array(old['saddle']['xyz_A']);freq,vectors=modes(pes,xyz,MASSES);definition=saddle_definition(xyz)
    reference=np.load(REPORT/'tiered_irc_fields.npz');result={};output=REPORT/'pas_rate_domain_probe.json'
    for kind in ['internal','cartesian']:
        provider=FieldProvider(pes,xyz,freq,vectors,kind,definition);metric=metric_jet(provider.geometry,MASSES,6)
        H=provider.hessian(np.zeros(6));C=reference[f'{kind}_0_reference_C'];Q=reference[f'{kind}_0_reference_Q']
        nf=normal_form(H,C,Q,metric,barrier=old['forward_classical_barrier_kcal']*CM_KCAL,window=100.)
        rows=[];result[kind]=rows
        for n in [2,4,6]:
            bath=states(n)
            for width in [.3,1.,2.,4.,6.]:
                tic=time.perf_counter()
                try:
                    data=canonical_sctst_flux(nf,bath,action_interval=(-width,width),temperatures_K=[500.,600.,800.,1000.,1500.])
                    row=dict(quanta=n,states=len(bath),width=width,log_flux=data['log_flux'],
                        slope=data['minimum_certified_slope_cm'],maximum_block=max(data['exact_spectral_block_sizes']),elapsed_s=time.perf_counter()-tic)
                except (ValueError,FloatingPointError) as exc:row=dict(quanta=n,width=width,rejected=str(exc))
                rows.append(row);output.write_text(json.dumps(serial(result),indent=2)+'\n');print(kind,n,width,row.get('rejected',row.get('elapsed_s')),flush=True)
    return result

if __name__=='__main__':run()
