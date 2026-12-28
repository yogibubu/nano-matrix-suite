import numpy as np
from matrix_kinetics.capture_joint_preconditioning import joint_data_map,phase_one_joint,smooth_joint


def test_joint_map_whitens_physical_residual_overlap_without_truncating():
    a=np.array([[1.,1.],[0.,1e-7],[1.,1.+1e-7]])
    transform,inverse,r=joint_data_map(a)
    assert r['coordinates_removed']==0 and r['original_condition']>1e7
    assert r['condition_bound']<1.000001
    np.testing.assert_allclose(inverse@transform,np.eye(2),atol=1e-8)
    x=np.array([.5,-.4]);np.testing.assert_allclose(a@transform@(inverse@x),a@x,atol=1e-8)


def test_joint_feasibility_preserves_positive_physical_constraint():
    d=np.array([[1.,1.],[0.,.1],[2.,1.]])
    truth=np.array([2.,-1.]);y=d@truth;s=np.array([[1.,0.]])
    x,r,_=phase_one_joint(d,y,s,np.array([1.5]),np.array([0.,0.]),physical_count=1)
    assert r['numerically_converged'] and r['within_accuracy_tube']
    assert x[0]>=1.5-1e-8
    np.testing.assert_allclose(d@x,y,atol=1e-8)


def test_smoothing_whitens_actual_quadratic_and_preserves_tube():
    d=np.array([[1.,.1],[2.,.3],[1.,.2]]);y=d@np.array([2.,-1.])
    s=np.array([[1.,0.]]);initial=np.array([2.,-1.])
    x,r,_=smooth_joint(d,y,s,np.array([1.7]),initial,np.diag([100.,1e-4]),
        np.empty((0,2)),np.empty(0),physical_count=1)
    assert r['numerically_converged'] and r['quadratic_condition_bound']<1.000001
    assert abs(d@x-y).max()<=1.+1e-8 and x[0]>=1.7-1e-8


def test_direct_quadratic_fit_accepts_infeasible_initial_point():
    d=np.array([[1.,.1],[2.,.3],[1.,.2]]);y=d@np.array([2.,-1.])
    x,r,_=smooth_joint(d,y,np.array([[1.,0.]]),np.array([1.7]),np.array([0.,0.]),
        np.diag([100.,1e-4]),np.empty((0,2)),np.empty(0),physical_count=1)
    assert r['numerically_converged'] and r['original_coordinates']['numerically_converged']
    assert r['actual_normalized_error']<1. and x[0]>=1.7-1e-8


def test_common_variable_units_preserve_large_magnitude_feasibility():
    d=np.array([[1.,.1],[2.,.3],[1.,.2]]);truth=np.array([2000.,-1000.]);y=d@truth
    x,r,_=phase_one_joint(d,y,np.array([[1.,0.]]),np.array([1700.]),np.zeros(2),physical_count=1,maxiter=50)
    assert r['joint_data_conditioning']['common_variable_unit']>1000.
    assert r['joint_data_conditioning']['initial_variable_norm']<=1.+1e-14
    assert r['numerically_converged'] and r['within_accuracy_tube']
    np.testing.assert_allclose(d@x,y,atol=1e-8)
    assert x[0]>=1700.-1e-8


def test_feasibility_acceptance_policy_changes_only_approved_bands():
    # The optimum error is 1.25, and the prescribed radial slope needs the
    # explicitly allowed 5e-7 observation-unit slack. Old gates must fail.
    d=np.array([[1.,0.],[1.,0.],[0.,1.]])
    y=np.array([-1.25,1.25,-5e-7]);shape=np.array([[0.,1.]])
    old_x,old,_=phase_one_joint(d,y,shape,np.array([0.]),np.zeros(2),physical_count=1)
    x,r,_=phase_one_joint(d,y,shape,np.array([0.]),np.zeros(2),physical_count=1,
        accuracy_limit=1.5,shape_relaxation=5e-7)
    assert old['numerically_converged'] and not old['within_accuracy_tube']
    assert r['numerically_converged'] and r['within_accuracy_tube']
    assert abs(d@x-y).max()<=1.5 and x[0]>=-1e-8
    assert (shape@x)[0]>=-5e-7-1e-8
    assert r['accuracy_limit']==1.5 and r['shape_slack_tolerance_in_observation_units']==5e-7


def test_checkpoint_translation_preserves_lp_rows_and_objective(monkeypatch):
    import matrix_kinetics.capture_joint_preconditioning as owner
    d=np.array([[1.,.1],[2.,.3],[1.,.2]]);y=np.array([.2,.7,-.3])
    s=np.array([[.4,.8]]);b=np.array([.1]);x0=np.array([-2e-3,3.2e7])
    def checked_solver(matrix,rhs,start,*,bound_count,variable_lower,linear,**kwargs):
        delta=np.array([.15,.003,-.2]);original=np.r_[delta[0],x0+delta[1:]]
        a=np.vstack((np.c_[np.ones(3),-d],np.c_[np.ones(3),d],np.c_[np.zeros(1),s]))
        lower=np.r_[-y,y,b-5e-7]
        np.testing.assert_allclose(matrix@delta-rhs,a@original-lower,rtol=0,atol=2e-8)
        np.testing.assert_array_equal(start[1:],0.)
        np.testing.assert_allclose(variable_lower,[0.,.002]);assert bound_count==2
        assert linear@delta==original[0]
        return delta,dict(numerically_converged=False),np.zeros(len(rhs))
    monkeypatch.setattr(owner,'solve_linear_constraints',checked_solver)
    x,_,_=owner.phase_one_checkpoint(d,y,s,b,x0,physical_count=1,shape_relaxation=5e-7)
    np.testing.assert_allclose(x,x0+np.array([.003,-.2]))


def test_checkpoint_native_bounds_recover_large_origin_without_clipping():
    from matrix_kinetics.capture_joint_preconditioning import phase_one_checkpoint
    d=np.array([[1.,0.],[1.,0.],[0.,1.]])
    x0=np.array([-.002,3.2e7]);y=np.array([-.5,.5,3.2e7])
    x,r,_=phase_one_checkpoint(d,y,np.array([[1.,0.]]),np.array([0.]),x0,
        physical_count=1,initial_slack=.502,accuracy_limit=1.5,shape_relaxation=5e-7)
    assert r['numerically_converged'] and r['within_accuracy_tube']
    assert x[0]>=0. and r['minimum_physical_increment']==0.
    np.testing.assert_allclose(x,[0.,3.2e7],atol=1e-8)


def test_checkpoint_qp_preserves_exact_quadratic(monkeypatch):
    import matrix_kinetics.capture_joint_preconditioning as owner
    d=np.array([[1.,.1],[2.,.3],[1.,.2]]);y=d@np.array([2.,-1.])
    x0=np.array([1.8,-.4]);reg=np.diag([100.,1e-4]);s=np.array([[1.,0.]])
    args=(d,y,s,np.array([1.7]),x0,reg,np.empty((0,2)),np.empty(0))
    q=owner.prepare_smoothing_coordinates(*args,physical_count=1)
    def checked_solver(matrix,rhs,start,*,hessian,linear,variable_lower,**kwargs):
        delta=np.array([.05,-.2]);x=x0+delta
        np.testing.assert_array_equal(hessian,q['h'])
        np.testing.assert_allclose(linear,q['h']@x0+q['c'])
        np.testing.assert_allclose(.5*delta@hessian@delta+linear@delta,
            .5*x@q['h']@x+q['c']@x-(.5*x0@q['h']@x0+q['c']@x0),atol=1e-12)
        np.testing.assert_allclose(variable_lower,-x0[:1])
        np.testing.assert_allclose(matrix@delta-rhs,q['actual'][:-1]@x-q['rhs'][:-1])
        return delta,dict(numerically_converged=False),np.zeros(len(rhs))
    monkeypatch.setattr(owner,'solve_linear_constraints',checked_solver)
    owner.smooth_checkpoint(*args,physical_count=1)


def test_checkpoint_qp_native_solver_qualifies_original_coordinates():
    from matrix_kinetics.capture_joint_preconditioning import smooth_checkpoint
    d=np.array([[1.,.1],[2.,.3],[1.,.2]]);y=d@np.array([2.,-1.])
    x,r,_=smooth_checkpoint(d,y,np.array([[1.,0.]]),np.array([1.7]),np.array([-.002,-1.]),
        np.diag([100.,1e-4]),np.empty((0,2)),np.empty(0),physical_count=1)
    assert r['numerically_converged'] and r['original_coordinates']['numerically_converged']
    assert x[0]>=1.7-1e-8 and r['actual_error_over_gate']<=1.


def test_bound_block_map_conditions_cross_coupled_quadratic_without_pruning():
    from scipy.linalg import block_diag
    from matrix_kinetics.capture_joint_preconditioning import bound_preserving_block_map
    k=np.diag([1e8,.01,10.]);cross=np.array([[1e4,.001,2.],[5e3,-.0002,-1.]])
    schur=np.array([[2.,.2],[.2,1.3]])
    h=np.block([[schur+cross@np.linalg.solve(k,cross.T),cross],[cross.T,k]])
    t,mapped,scales,r=bound_preserving_block_map(h,2)
    assert np.linalg.cond(h)>1e9 and r['condition']<2.
    np.testing.assert_allclose(mapped,block_diag(scales[:,None]*schur*scales[None,:],np.eye(3)),atol=1e-12)
    np.testing.assert_allclose(t[:2,:2],np.diag(scales));np.testing.assert_array_equal(t[:2,2:],0.)
    assert r['coefficients_pruned']==0 and r['native_physical_bounds_preserved']


def test_block_checkpoint_preserves_original_objective_and_all_rows(monkeypatch):
    import matrix_kinetics.capture_joint_preconditioning as owner
    d=np.array([[1.,.1],[2.,.3],[1.,.2]]);y=d@np.array([2.,-1.])
    x0=np.array([1.8,-.4]);args=(d,y,np.array([[1.,0.]]),np.array([1.7]),x0,
        np.diag([100.,1e-4]),np.empty((0,2)),np.empty(0))
    q=owner.prepare_smoothing_coordinates(*args,physical_count=1)
    t,hh,scale,_=owner.bound_preserving_block_map(q['h'],1)
    def checked_solver(matrix,rhs,start,*,hessian,linear,variable_lower,**kwargs):
        z=np.array([.03,-.05]);delta=t@z
        np.testing.assert_allclose(matrix,q['actual'][:-1]@t)
        np.testing.assert_allclose(rhs,q['rhs'][:-1]-q['actual'][:-1]@x0)
        np.testing.assert_allclose(hessian,hh)
        np.testing.assert_allclose(linear,t.T@(q['h']@x0+q['c']))
        np.testing.assert_allclose(.5*z@hessian@z+linear@z,.5*delta@q['h']@delta+(q['h']@x0+q['c'])@delta)
        np.testing.assert_allclose(variable_lower,-x0[:1]/scale)
        return z,dict(numerically_converged=False),np.zeros(len(rhs))
    monkeypatch.setattr(owner,'solve_linear_constraints',checked_solver)
    owner.smooth_checkpoint(*args,physical_count=1,block_coordinates=True)


def test_block_checkpoint_native_solver_checks_original_kkt():
    from matrix_kinetics.capture_joint_preconditioning import smooth_checkpoint
    d=np.array([[1.,.1],[2.,.3],[1.,.2]]);y=d@np.array([2.,-1.])
    x,r,_=smooth_checkpoint(d,y,np.array([[1.,0.]]),np.array([1.7]),np.array([-.002,-1.]),
        np.diag([100.,1e-4]),np.empty((0,2)),np.empty(0),physical_count=1,block_coordinates=True)
    assert r['numerically_converged'] and r['original_coordinates']['numerically_converged']
    assert x[0]>=1.7-1e-8 and r['actual_error_over_gate']<=1.
    assert r['block_coordinate_conditioning']['condition']<2.


def test_block_checkpoint_reconstructs_native_bound_at_large_origin(monkeypatch):
    import matrix_kinetics.capture_joint_preconditioning as owner
    d=np.array([[1.,.1],[2.,.3],[1.,.2]]);y=np.zeros(3)
    def at_bound(matrix,rhs,start,*,variable_lower,**kwargs):
        z=np.r_[variable_lower,0.]
        return z,dict(numerically_converged=False),np.zeros(len(rhs))
    monkeypatch.setattr(owner,'solve_linear_constraints',at_bound)
    x,r,_=owner.smooth_checkpoint(d,y,np.array([[1.,0.]]),np.array([0.]),np.array([3.2e7,-1.]),
        np.eye(2),np.empty((0,2)),np.empty(0),physical_count=1,block_coordinates=True)
    assert x[0]==0. and r['minimum_physical_increment']==0.


def test_common_block_unit_balances_curvature_without_changing_qp(monkeypatch):
    import matrix_kinetics.capture_joint_preconditioning as owner
    d=np.array([[1.,.1],[2.,.3],[1.,.2]]);y=np.zeros(3);x0=np.array([3.2e7,-1.])
    args=(d,y,np.array([[1.,0.]]),np.array([0.]),x0,np.eye(2),np.empty((0,2)),np.empty(0))
    q=owner.prepare_smoothing_coordinates(*args,physical_count=1)
    t,h,scales,_=owner.bound_preserving_block_map(q['h'],1)
    g=t.T@(q['h']@x0+q['c']);unit=max(1.,np.linalg.norm(g,ord=np.inf)/np.linalg.norm(h,ord=np.inf))
    def checked_solver(matrix,rhs,start,*,hessian,linear,variable_lower,**kwargs):
        np.testing.assert_allclose(hessian,h*unit**2)
        np.testing.assert_allclose(linear,g*unit)
        np.testing.assert_allclose(matrix,q['actual'][:-1]@t*unit,rtol=1e-14)
        np.testing.assert_allclose(rhs,q['rhs'][:-1]-q['actual'][:-1]@x0)
        np.testing.assert_allclose(variable_lower,-x0[:1]/(scales*unit))
        scale=max(1.,np.linalg.norm(hessian,ord=np.inf),np.linalg.norm(linear,ord=np.inf))
        assert .1<np.linalg.eigvalsh(hessian/scale).min()<2.
        return np.zeros(2),dict(numerically_converged=False),np.zeros(len(rhs))
    monkeypatch.setattr(owner,'solve_linear_constraints',checked_solver)
    x,r,_=owner.smooth_checkpoint(*args,physical_count=1,block_coordinates=True,common_variable_units=True)
    np.testing.assert_allclose(x,x0,rtol=1e-15,atol=1e-8)
    assert r['block_coordinate_conditioning']['generic_objective_normalization_unchanged']


def test_common_block_unit_native_solver_preserves_original_gates():
    from matrix_kinetics.capture_joint_preconditioning import smooth_checkpoint
    d=np.array([[1.,.1],[2.,.3],[1.,.2]]);y=d@np.array([2.,-1.])
    x,r,_=smooth_checkpoint(d,y,np.array([[1.,0.]]),np.array([1.7]),np.array([-.002,-1.]),
        np.diag([100.,1e-4]),np.empty((0,2)),np.empty(0),physical_count=1,
        block_coordinates=True,common_variable_units=True)
    assert r['numerically_converged'] and r['original_coordinates']['numerically_converged']
    assert x[0]>=1.7-1e-8 and r['actual_error_over_gate']<=1.


def test_common_block_unit_keeps_zero_bound_exact_at_large_origin(monkeypatch):
    import matrix_kinetics.capture_joint_preconditioning as owner
    def at_bound(matrix,rhs,start,*,variable_lower,**kwargs):
        return np.r_[variable_lower,0.],dict(numerically_converged=False),np.zeros(len(rhs))
    monkeypatch.setattr(owner,'solve_linear_constraints',at_bound)
    d=np.array([[1.,.1],[2.,.3],[1.,.2]])
    x,_,_=owner.smooth_checkpoint(d,np.zeros(3),np.array([[1.,0.]]),np.array([0.]),np.array([3.2e7,-1.]),
        np.eye(2),np.empty((0,2)),np.empty(0),physical_count=1,block_coordinates=True,common_variable_units=True)
    assert x[0]==0.
