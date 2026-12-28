from matrix_zaff.reduced_internal import hybrid_coupling_neighborhood


def test_geminal_interaction_survives_a_normal_bending_block():
 d=hybrid_coupling_neighborhood(((0,1),(0,2),(3,4),(0,1,2,3)),
     bond_atoms={0:(0,1),1:(0,2),2:(3,4)},bend_memberships={3:((1,0,2),)})
 assert (0,1,3)in d['geminal_triples']
 assert (0,2)not in d['near_pairs']
 assert (2,3)in d['near_pairs']
 assert len(d['geminal_triples'])==1
