import numpy as np
from matrix_gf.path_pas import classify_path_modes


def test_constant_strong_couplings_are_auxiliary_not_primary():
 w=np.tile([800.,1200.,1600.],(3,1));x=np.tile(np.ones((3,3))*20.,(3,1,1))
 r=classify_path_modes([-1.,0.,1.],w,x,temperatures_K=[300.])
 assert r['primary_modes']==[]
 assert r['auxiliary_modes']==[0,1,2]


def test_varying_star_requires_only_one_primary_and_retains_all_modes():
 w=np.tile([800.,1200.,1600.,2000.],(3,1));x=np.zeros((3,4,4))
 x[0,0,1:]=x[0,1:,0]=100.;x[2,0,1:]=x[2,1:,0]=-100.
 r=classify_path_modes([-1.,0.,1.],w,x,temperatures_K=[300.])
 assert r['primary_modes']==[0]
 assert max(r['residual_uncovered_row_proxy_cm'])<=10.
 assert sorted(r['primary_modes']+r['auxiliary_modes']+r['spectator_modes'])==list(range(4))


def test_near_degenerate_group_is_promoted_as_a_whole():
 w=np.tile([800.,804.,1600.],(3,1));x=np.zeros((3,3,3))
 r=classify_path_modes([-1.,0.,1.],w,x,temperatures_K=[300.],primary_seed=[0])
 assert r['primary_modes']==[0,1]
