"""Finite pole-free exterior-completion sensitivity; no new PES acquisition."""
from dataclasses import replace
import json
import numpy as np
import refit_ethane_strong_pair as refit


def main():
    refit.guard()
    from matrix_dvr.rational_pair import RationalPairInteraction
    import qualify_ethane_mixed_tail as solver
    fit=json.loads((refit.OUT/'fit.json').read_text());row=fit['profiles'][0]
    model=RationalPairInteraction.from_dict(row['fit']);diagonal=refit.diagonal_profiles()
    reference=np.load(refit.OUT/'pair_1_4_M24.npz');reports=[]
    for fraction in (.25,.75):
        out=refit.OUT/f'cap_fraction_{fraction:g}';out.mkdir(exist_ok=True)
        current=replace(model,cap_width=model.cap_width*fraction/.5)
        current=RationalPairInteraction.from_dict(current.to_dict())
        def potential(q,current=current):
            return diagonal[1][0](q[:,0])+diagonal[4][0](q[:,1])+current.evaluate(q)
        descriptor=dict(fit);descriptor['profiles']=[dict(row,fit=current.to_dict())]
        descriptor=json.loads(json.dumps(descriptor))
        path=out/'fit.json'
        if path.exists() and json.loads(path.read_text())!=descriptor:raise ValueError('Preserve completion-control checkpoints when source changes')
        refit.save(path,descriptor)
        solver.OUT=out;solver.profiles=lambda:[([1,4],potential,current.evaluate)]
        solver.base.fitted_profiles=lambda:([diagonal[i]for i in sorted(diagonal)],[])
        solver.spectra()
        spectrum=np.load(out/'pair_1_4_M24.npz')
        difference=spectrum['coupled_partition']/reference['coupled_partition']-1
        control=json.loads((out/'spectra_summary.json').read_text())['pairs'][0]
        reports.append(dict(cap_fraction=fraction,cap_width=current.cap_width,modal_basis_count=24,
            partition_20_to_24_relative_change=control['partition_20_to_24_relative_change'],partition_relative_change=difference,
            maximum_partition_relative_change=float(max(abs(difference)))))
        print('COMPLETION_CONTROL',fraction,difference,flush=True)
    refit.save(refit.OUT/'completion_controls.json',dict(temperatures_K=reference['temperatures_K'],variants=reports,
        maximum_relative_change=max(r['maximum_partition_relative_change']for r in reports),
        training_and_reserved_values_unchanged=True,new_PES_calls=0,
        scope='finite-basis conditional pair excitation partition; not a full molecular rate uncertainty'))


if __name__=='__main__':main()
