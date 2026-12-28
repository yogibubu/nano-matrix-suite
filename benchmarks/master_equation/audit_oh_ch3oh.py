"""Audit the existing OH+methanol inputs without acquiring new source points."""
from pathlib import Path
import argparse
import json

from matrix_kinetics.master_equation.evidence import audit_input_artifacts


def run(root,output):
    base='output/reduced_periodic/RC/'
    specifications=[dict(name='complex anharmonic field',path='output/anharmonic_fields/RC/field.npz'),
        dict(name='complex anharmonic statistics',path='output/rate_assembly/RC/statistics.json',checks={'qualified':True}),
        dict(name='C-O scalar torsional fit',path=base+'C_O/interpolant_qualification.json',checks={'fit.status':'fit_validated'}),
        dict(name='OH scalar torsional fit',path=base+'OH_orientation/interpolant_qualification.json',checks={'fit.status':'fit_validated'}),
        dict(name='C-O quadratic SAM response',path=base+'C_O/shared_shape_SAM_qualification.json',checks={'status':'quadratic_response_reduction_qualified'}),
        dict(name='OH quadratic SAM response',path=base+'OH_orientation/shared_shape_SAM_qualification.json',checks={'status':'quadratic_response_reduction_qualified'}),
        dict(name='resolved loose capture flux',path='output/master_equation/capture_flux.json',checks={'qualified':True}),
        dict(name='resolved shared tight channel fluxes',path='output/master_equation/tight_fluxes.json',checks={'qualified':True})]
    result=audit_input_artifacts(root,specifications)
    result['scope']='Existing source inventory for a new pressure-dependent model; earlier high-pressure CH-channel rates are not reclassified.'
    result['LAM_approximation']='Existing local quadratic SAM relaxation; this does not assert full nonlinear PES relaxation.'
    result['action']='Reuse qualified scalar fits; assemble the complex field/statistics and consistent E,J capture/tight fluxes before producing molecular ME rates.'
    Path(output).write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args();run(args.source,args.output)
