"""Audit endpoint Duschinsky screening in Cartesian and common Cs GIC maps."""
import json
import numpy as np
from qualify_pas_h2co import (
    ARCHIVE,
    CM_PER_HARTREE,
    FieldProvider,
    FormaldehydeSurface,
    MASSES,
    OUTPUT,
    REPORT,
    SonicVPT2Input,
    TransitionStateField,
    align_eckart,
    modes,
    saddle_definition,
    save,
    screen_pas_modes,
    serial,
)
from reduced_molecular_models import KANG


def run():
    record=json.loads(OUTPUT.read_text());previous=json.loads((REPORT/'h2co_elimination_validation.json').read_text())
    pes=FormaldehydeSurface();xyz=np.array(previous['saddle']['xyz_A']);f,V=modes(pes,xyz,MASSES)
    minimum=align_eckart(np.array(previous['minimum']['xyz_A']),xyz,MASSES);rf,R=modes(pes,minimum,MASSES)
    definition=saddle_definition(xyz);refs=dict(np.load(REPORT/'tiered_irc_fields.npz'));data=dict(np.load(ARCHIVE));out={}
    for kind in ['internal','cartesian']:
        J=R.T@V
        if kind=='internal':
            a=FieldProvider(pes,xyz,f,V,kind,definition);b=FieldProvider(pes,minimum,rf,R,kind,definition)
            J=np.linalg.solve(b.K*np.sqrt(rf/KANG)[None,:],a.K*np.sqrt(abs(f)/KANG)[None,:])
        norm=np.linalg.norm(J,axis=0);screenJ=J/norm[None,:]
        metric=tuple(data[f'{kind}_metric_{k}'] for k in ['G','G1','G2','scalar'])
        H=data[f'{kind}_H'];C=refs[f'{kind}_0_reference_C'];Q=refs[f'{kind}_0_reference_Q']
        source=SonicVPT2Input(H/CM_PER_HARTREE,C/CM_PER_HARTREE,Q/CM_PER_HARTREE,*metric,'semidiagonal_model')
        modal=TransitionStateField.from_trinity(source)
        screened=screen_pas_modes(modal.signed_frequencies_cm,modal.cubic_cm,V,primary_modes=[0],reaction_mode=0,
            metric_first_cm=modal.metric_first_cm,alpha_threshold=.05,beta_threshold=.5,endpoint_overlap=screenJ)
        baselineJ=R.T@V
        baselineJ/=np.linalg.norm(baselineJ,axis=0)[None,:]
        baseline=screen_pas_modes(modal.signed_frequencies_cm,modal.cubic_cm,V,primary_modes=[0],reaction_mode=0,
            metric_first_cm=modal.metric_first_cm,alpha_threshold=.05,beta_threshold=.5,endpoint_overlap=baselineJ)
        record['charts'][kind]['screening']=baseline
        record['charts'][kind]['endpoint_convention']='aligned mass-weighted Cartesian endpoint modes, column-normalized screening weights'
        if kind=='internal':
            record['charts'][kind]['common_GIC_endpoint_screening']=screened
            record['charts'][kind]['common_GIC_endpoint_map']=J
        out[kind]=dict(raw_endpoint_map=J,column_norms=norm,screening=screened,
            normalization='column-normalized mass-normal endpoint map; no orthogonality assumption for common GIC map')
        print(kind,screened['primary_modes'],screened['auxiliary_modes'],screened['spectator_modes'],flush=True)
    result=dict(schema='matrix.pas_endpoint_audit.v1',charts=out,
        note='supplementary endpoint screen; production assignment also passes actual IRC and kinetic error controls')
    record['endpoint_overlap_cartesian']=R.T@V
    save(record)
    (REPORT/'pas_endpoint_screening.json').write_text(json.dumps(serial(result),indent=2)+'\n')
    return result

if __name__=='__main__':run()
