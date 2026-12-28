"""Training qualification precedes prediction-score selection."""
import pytest
from matrix_kinetics.capture_pair_fit import select_training_admissible_candidate


def candidate(name,energy,gradient,score,control_error):
    return dict(name=name,training_energy_max=energy,training_gradient_max=gradient,
                score=score,excluded_energy_error=control_error,training_pass=True)


def test_training_gate_rejects_lower_score_even_with_better_excluded_error():
    rows=[candidate('underfit',2e-4,1e-5,1.,0.),candidate('admissible',1e-5,1e-4,3.,.1),
          candidate('higher_training_score',1e-5,1e-5,5.,0.)]
    selected=select_training_admissible_candidate(rows)
    assert selected['name']=='admissible'
    # Neither a stale flag nor an excluded-observation value overrides gates.
    rows[0]['excluded_energy_error']=1000.
    rows[1]['excluded_energy_error']=0.
    assert select_training_admissible_candidate(rows)['name']=='admissible'


def test_all_rejected_candidates_do_not_produce_a_field():
    rows=[candidate('bad_energy',2e-4,0.,0.,0.),candidate('bad_gradient',0.,2e-4,0.,0.),
          candidate('nonfinite',float('nan'),0.,0.,0.)]
    with pytest.raises(ValueError,match='no training-admissible'):
        select_training_admissible_candidate(rows)


def test_training_thresholds_include_equality_and_ties_preserve_order():
    rows=[candidate('first',1e-4,1e-4,2.,1.),candidate('second',0.,0.,2.,0.)]
    assert select_training_admissible_candidate(rows)['name']=='first'
    with pytest.raises(ValueError,match='positive training tolerances'):
        select_training_admissible_candidate(rows,energy_tolerance=float('nan'))
