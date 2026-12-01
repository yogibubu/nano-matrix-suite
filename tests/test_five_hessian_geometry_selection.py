import numpy as np
import pytest
from matrix_architect.reaction_path_hessian_fit import select_five_hessian_centers

def data():
    s=np.array([-1.,-.7,-.5,-.3,-.15,-.05,0.,.15,.5,.7,1.4])
    return s,np.tanh(s)

def test_exact_budget_and_saddle():
    s,u=data();i=select_five_hessian_centers(s,u)
    assert len(i)==6 and len(set(i))==6
    assert sum(s[list(i)]<0)==3 and sum(s[list(i)]>0)==2
    assert 0. in s[list(i)]

def test_progress_origin_scale_and_orientation_do_not_select_rates():
    s,u=data();i=select_five_hessian_centers(s,u)
    assert i==select_five_hessian_centers(s,2*u+15)
    assert i==select_five_hessian_centers(s,-u)

@pytest.mark.parametrize('bad',['nonmonotone','missing_saddle','unordered','few_reactant','nonfinite'])
def test_bad_geometry_fails(bad):
    s,u=data()
    if bad=='nonmonotone':u[2]=u[1]-1
    if bad=='missing_saddle':s[s==0]=.01
    if bad=='unordered':s[[1,2]]=s[[2,1]]
    if bad=='few_reactant':s=s[4:];u=u[4:]
    if bad=='nonfinite':u[2]=np.nan
    with pytest.raises(ValueError):select_five_hessian_centers(s,u)
