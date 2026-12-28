"""Energy/force-only periodic fitting without finite-difference derivatives."""
from unittest import TestCase, main
import numpy as np
from matrix_architect.multiminimum import MultiMinimumFourierSurface
from matrix_architect.fourier_force_fit import fit_fourier_energy_gradient,fit_regularized_fourier_energy_gradient


class FourierForceFitTests(TestCase):
    def test_exact_two_mode_surface(self):
        waves=((2,0),(0,2),(2,2))
        source=MultiMinimumFourierSurface(waves,.3,(.1,-.2,.04),(.03,.01,-.02))
        points=np.random.default_rng(123).uniform(-2,2,(12,2))
        values=[source.derivatives(q) for q in points]
        surface,audit=fit_fourier_energy_gradient(points,[v[0] for v in values],
            [v[1] for v in values],waves,derivative_weight_radian=.15)
        self.assertEqual(audit['rank'],7)
        for point in np.random.default_rng(321).uniform(-2,2,(4,2)):
            for actual,expected in zip(surface.derivatives(point),source.derivatives(point)):
                np.testing.assert_allclose(actual,expected,atol=1e-13)

    def test_noisy_energy_gradient_damps_the_high_harmonic(self):
        phases = np.linspace(0.0, 2 * np.pi, 96, endpoint=False)
        energies = np.cos(phases) + 0.1 * np.cos(20 * phases) + 0.01 * np.cos(7 * phases)
        gradients = -np.sin(phases)
        surface, _ = fit_fourier_energy_gradient(
            phases[:, None], energies, gradients[:, None], [(1,), (20,)],
            derivative_weight_radian=0.02,
        )
        self.assertAlmostEqual(surface.cosine_coefficients_hartree[0], 1.0, places=6)
        self.assertLess(abs(surface.cosine_coefficients_hartree[1]), 0.01)

    def test_invalid_and_rank_deficient(self):
        with self.assertRaises(ValueError):
            fit_fourier_energy_gradient([[0.]],[1.],[[0.]],[(1,),(2,)])
        with self.assertRaises(ValueError):
            fit_fourier_energy_gradient([[0.],[1.]],[1.,1.],[[0.],[0.]],[(1.5,)])
        with self.assertRaises(ValueError):
            fit_fourier_energy_gradient([[0.]],[1.],[[float('nan')]],[(1,)])

    def test_reference_energy_and_gradient_are_exact(self):
        points=np.linspace(-1,1,7)[:,None]
        energies=np.cos(points[:,0])+.01*np.arange(7)
        gradients=-np.sin(points)
        fit,audit=fit_fourier_energy_gradient(points,energies,gradients,[(1,)],anchor_index=3)
        energy,gradient,_=fit.derivatives(points[3])
        self.assertAlmostEqual(energy,energies[3],places=13)
        np.testing.assert_allclose(gradient,gradients[3],atol=1e-13)
        self.assertLess(audit['maximum_weighted_anchor_residual_hartree'],1e-13)

    def test_regularized_underdetermined_anchor_and_inversion(self):
        q=np.array([[.2], [.4], [.7]])
        e=1-np.cos(2*q[:,0]);g=2*np.sin(2*q)
        fit,audit=fit_regularized_fourier_energy_gradient(q,e,g,[(2,),(4,),(6,),(8,)],
            regularization=1e-6,anchor_index=0,even_origin_radian=[0.])
        value,gradient,_=fit.derivatives(q[0])
        self.assertAlmostEqual(value,e[0],places=12)
        np.testing.assert_allclose(gradient,g[0],atol=1e-12)
        self.assertAlmostEqual(fit.derivatives([.3])[0],fit.derivatives([-.3])[0],places=12)
        self.assertLess(audit['maximum_weighted_anchor_residual_hartree'],1e-12)
        for invalid in (0.,-1.,float('nan')):
            with self.assertRaises(ValueError):
                fit_regularized_fourier_energy_gradient(q,e,g,[(2,)],regularization=invalid)
        with self.assertRaises(ValueError):
            fit_regularized_fourier_energy_gradient(q,e,g,[(2.5,)])

    def test_regularized_incompatible_anchor(self):
        with self.assertRaises(ValueError):
            fit_regularized_fourier_energy_gradient([[0.],[.2]],[0.,1.],[[1.],[0.]],
                [(2,)],even_origin_radian=[0.])

    def test_periodic_lower_bound_and_reference(self):
        q=np.array([[0.],[.3],[.8]])
        grid=np.linspace(-np.pi,np.pi,65)[:,None]
        fit,audit=fit_regularized_fourier_energy_gradient(q,[0.,2.,1.],[[0.],[5.],[-2.]],
            [(1,),(2,),(3,)],regularization=1e-5,anchor_index=0,
            lower_bound_points=grid,lower_bound_values=-.1)
        self.assertGreaterEqual(min(fit.derivatives(x)[0] for x in grid),-.100001)
        self.assertAlmostEqual(fit.derivatives([0.])[0],0.,places=11)
        self.assertAlmostEqual(fit.derivatives([0.])[1][0],0.,places=11)
        self.assertLess(audit['maximum_shape_violation'],1e-6)
        with self.assertRaises(ValueError):
            fit_regularized_fourier_energy_gradient(q,[0.,2.,1.],[[0.],[5.],[-2.]],
                [(1,)],lower_bound_values=-.1)

    def test_regularized_reference_hessian_is_exact(self):
        waves=((1,0),(0,1),(1,1),(1,-1),(2,0),(0,2))
        source=MultiMinimumFourierSurface(waves,.3,(.1,-.2,.04,.03,.01,.02),(.03,.01,-.02,.01,.02,.03))
        q=np.vstack([np.zeros((1,2)),np.random.default_rng(42).uniform(-2.,2.,(9,2))])
        observations=[source.derivatives(v)for v in q]
        h=observations[0][2]
        fit,audit=fit_regularized_fourier_energy_gradient(q,[v[0]for v in observations],
            [v[1]for v in observations],waves,regularization=.1,derivative_weight_radian=.3,
            reference_hessian=h)
        for actual,expected in zip(fit.derivatives(q[0]),observations[0]):
            np.testing.assert_allclose(actual,expected,atol=1e-12)
        self.assertTrue(audit['reference_hessian_constrained'])
        with self.assertRaises(ValueError):
            fit_regularized_fourier_energy_gradient(q,[v[0]for v in observations],
                [v[1]for v in observations],waves,reference_hessian=[[1.,2.],[0.,1.]])

    def test_training_only_selection(self):
        from matrix_architect.periodic_force_selection import select_periodic_force_fields
        q=np.linspace(0.,1.,6)[:,None];e=1-np.cos(2*q[:,0]);g=2*np.sin(2*q)
        report,fields=select_periodic_force_fields(q,e,g,[dict(wavevectors=[(2,)],regularization=1e-8,
            derivative_weight_radian=.3)],anchor_index=0,shape_points=np.linspace(-np.pi,np.pi,33)[:,None],
            minimum_energy=-.01,energy_scale=.01,gradient_scale=.01)
        self.assertEqual(report['selected_index'],0)
        self.assertFalse(report['selection_uses_external_controls'])
        self.assertEqual(set(fields),{0})
        self.assertLess(report['candidates'][0]['deletion_score'],.01)


if __name__=='__main__':main()
