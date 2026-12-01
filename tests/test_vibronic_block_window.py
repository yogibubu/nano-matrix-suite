import itertools
import numpy as np
import pytest
from scipy.stats import qmc
from matrix_trinity.vibronic_block_window import PositiveBlockWindowProposal


def test_backward_positive_proposal_and_exact_selected_mass():
    lines = [(np.array([0., .7, 1.3]), np.array([.5, .3, .2])),
             (np.array([0., .6]), np.array([.6, .4]))]
    target = 1.15; sigma = .22
    proposal = PositiveBlockWindowProposal(lines, target_cm=target, sigma_cm=sigma, bin_width_cm=.001)
    rows = np.array(list(itertools.product(range(3), range(2))))
    exact = np.array([lines[0][1][a]*lines[1][1][b]*np.exp(-.5*((lines[0][0][a]+lines[1][0][b]-target)/sigma)**2)
                      /(sigma*np.sqrt(2*np.pi)) for a, b in rows])
    np.testing.assert_allclose(proposal.exact_window_contributions(rows), exact, atol=1e-14)
    assert proposal.diagnostics['root_window_density_per_cm'] == pytest.approx(exact.sum(), rel=.001)
    sampled = proposal.sample(qmc.Sobol(2, scramble=True, seed=8190).random_base2(12))
    counts = np.array([np.mean(np.all(sampled == row, axis=1)) for row in rows])
    np.testing.assert_allclose(counts, exact/exact.sum(), atol=.01)
    assert proposal.diagnostics['coupled_basis_convergence_certified'] is False


def test_original_block_labels_zero_strengths_and_guards():
    lines = [(np.array([0., 1., 1e7]), np.array([0., .8, .2]))]
    proposal = PositiveBlockWindowProposal(lines, target_cm=1., sigma_cm=.1, bin_width_cm=.01)
    np.testing.assert_array_equal(proposal.sample(np.array([[0.], [.5], [.999]])), np.ones((3, 1), int))
    assert proposal.exact_window_contributions(np.array([[1]]))[0] == pytest.approx(.8/(.1*np.sqrt(2*np.pi)))
    with pytest.raises(ValueError): proposal.exact_window_contributions(np.array([[0]]))
    with pytest.raises(ValueError): proposal.sample(np.ones((1, 1)))
    with pytest.raises(ValueError): proposal.exact_window_contributions(np.array([[1], [1]]))
    with pytest.raises(MemoryError):
        PositiveBlockWindowProposal(lines, target_cm=1., sigma_cm=.1, bin_width_cm=.001, maximum_workspace_bytes=1)
