from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from extend_energy_grained_reference import reusable_pairs


def test_changed_exclusion_is_rejected_only_when_a_rank_seven_path_can_visit_it():
    states=np.array([[0],[1],[8]])
    pairs=np.array([[0,1],[1,2],[0,2]])
    changed=np.array([[5]])
    # This vertex is within seven steps of every endpoint; the combined
    # endpoint distance is the conservative perturbative-path criterion.
    keep=reusable_pairs(pairs,states,changed,np.array([0,1,2,3]),np.array([0,0,0]))
    np.testing.assert_array_equal(keep,[True,False,False])
