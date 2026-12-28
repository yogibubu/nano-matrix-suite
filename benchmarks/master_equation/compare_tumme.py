"""Independent TUMME 2023 CSE solver on identical finite-grain coefficients.

This is a solver/component comparison, not a molecular benchmark or a claim
that the two codes use the same default collision normalization. TUMME sources
are obtained unchanged from DOI 10.5281/zenodo.7943284, outside the repository.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib
import json
import platform
import subprocess
import sys


def main():
    if subprocess.check_output(["scutil", "--get", "ComputerName"], text=True).strip() != "Mac Studio di Vincenzo":
        raise SystemExit("verified Mac Studio required")
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root/'packages/matrix-kinetics/src'))
    reference = root/'reference/TUMME2023/src'
    sys.path.insert(0, str(reference))
    import numpy as np
    import me_lib
    from matrix_kinetics.master_equation import (StateMeasure, ExponentialDownOperator,
        MasterEquationBuilder, BathCoupledEquation, equilibrium_population)
    records = []
    for frequency in (1., 100., 10000.):
        state = StateMeasure('A', np.arange(12)*100+50, np.full(12,100.),
                             np.log(np.arange(1,13)**2), 'common', ('SAM', 'rotation'))
        pi = equilibrium_population([state], 300)
        sink = np.linspace(.01,.03,12)
        bath = ExponentialDownOperator(state,300,200,frequency)
        chemical = MasterEquationBuilder([state],300).add_sink('A','products',sink).build()
        model = BathCoupledEquation(chemical,[('A',bath)])
        ours = model.chemical_modes(minimum_separation=1.)
        collision = np.column_stack([bath@v for v in np.eye(12)])
        well = NS(size=12, collid=NS(Z=frequency), kernel=np.eye(12)+collision/frequency,
                  sqrt_bolztmann=np.sqrt(pi), Q_real=1., Q_static=1.)
        gvr = NS(well_stack=[well], bim_stack=[NS(Q_real=1.)],
                 rxn_map=[[None,NS(kE=sink)], [NS(dk=pi*sink),None]],
                 cycle_param=NS(T=300.,p=1.,ener_step=100.,ener_ref=0.),
                 precision='double', printkernelname=None, merge_threshold=1.)
        def error(message):
            raise RuntimeError(message)
        reference_solver = me_lib.MasterEquation()
        reference_solver.solveRateConstant(gvr,NS(error=error))
        # TUMME uses W=-M and positive decay eigenvalues, in arbitrary
        # consistent coefficient units for this component-level comparison.
        matrix_error = np.max(np.abs(reference_solver.W + chemical.generator.toarray()+collision))
        relative = abs(reference_solver.L[0]+ours.eigenvalues_s1[0])/abs(reference_solver.L[0])
        records.append(dict(collision_frequency_s1=frequency,
            reference_decay_s1=float(reference_solver.L[0]),
            our_decay_s1=float(-ours.eigenvalues_s1[0]),
            decay_relative_difference=float(relative), generator_maximum_difference=float(matrix_error)))
        if relative > 1e-8 or matrix_error > 1e-9:
            raise AssertionError(records[-1])
    # A two-well case also exercises the independent interwell assembler
    # and the orientation of the phenomenological rate matrix.
    a=StateMeasure('A',np.arange(6)*100+50,np.full(6,100.),np.log(np.arange(1,7)),
                   'common',('SAM','rotation'))
    b=StateMeasure('B',a.energy_cm,a.width_cm,a.log_counts+np.log(2),a.reference,a.sectors)
    builder=MasterEquationBuilder([a,b],300)
    from matrix_kinetics.master_equation.states import C_CM_S
    builder.add_isomerization('A','B',np.arange(6),np.arange(6),.03*np.exp(a.log_counts)/(100*C_CM_S))
    loss_a=np.full(6,.005);loss_b=np.full(6,.02)
    chemical=builder.add_sink('A','products',loss_a).add_sink('B','products',loss_b).build()
    bath_a=ExponentialDownOperator(a,300,200,1000)
    bath_b=ExponentialDownOperator(b,300,200,1000)
    model=BathCoupledEquation(chemical,[('A',bath_a),('B',bath_b)])
    reduction=model.chemical_modes()
    if not reduction.valid:
        raise RuntimeError(reduction.reason)
    pi=equilibrium_population([a,b],300)
    wells=[];collision=np.zeros((12,12))
    for i,bath in enumerate((bath_a,bath_b)):
        indices=slice(i*6,(i+1)*6)
        local=np.column_stack([bath@v for v in np.eye(6)])
        collision[indices,indices]=local
        wells.append(NS(size=6,collid=NS(Z=1000.),kernel=np.eye(6)+local/1000,
                        sqrt_bolztmann=np.sqrt(pi[indices]),Q_real=float(pi[indices].sum()),
                        Q_static=float(pi[indices].sum())))
    forward=np.array([chemical.generator[i+6,i] for i in range(6)])
    reverse=np.array([chemical.generator[i,i+6] for i in range(6)])
    gvr=NS(well_stack=wells,bim_stack=[NS(Q_real=1.)],
        rxn_map=[[None,NS(kE=forward),NS(kE=loss_a)],
                 [NS(kE=reverse),None,NS(kE=loss_b)],
                 [NS(dk=pi[:6]*loss_a),NS(dk=pi[6:]*loss_b),None]],
        cycle_param=NS(T=300.,p=1.,ener_step=100.,ener_ref=0.),
        precision='double',printkernelname=None,merge_threshold=1.)
    reference_solver=me_lib.MasterEquation()
    reference_solver.solveRateConstant(gvr,NS(error=error))
    difference=np.max(np.abs(reference_solver.W+chemical.generator.toarray()+collision))
    relative=np.max(abs(reference_solver.L[:2]+reduction.eigenvalues_s1[:2])/reference_solver.L[:2])
    rate_difference=max(abs(reference_solver.K[0,1]-reduction.rates_s1[1,0]),
                        abs(reference_solver.K[1,0]-reduction.rates_s1[0,1]))
    records.append(dict(wells=2,states=12,collision_frequency_s1=1000,
        decay_relative_difference=float(relative),generator_maximum_difference=float(difference),
        isomerization_rate_maximum_difference_s1=float(rate_difference)))
    if relative>1e-8 or difference>1e-9 or rate_difference>1e-8:
        raise AssertionError(records[-1])
    report = dict(scope='Independent unmodified TUMME 2023 CSE solver; identical supplied finite-grain kernels.',
        source_doi='10.5281/zenodo.7943284', host=platform.node(), rows=records,
        reference_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in reference.glob('*.py')})
    output=root/'qualification/tumme.json'
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['rows'],indent=2))


if __name__ == '__main__':
    main()
