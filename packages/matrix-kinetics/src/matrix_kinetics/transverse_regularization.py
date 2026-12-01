"""Compatibility calls to the shared DVR regularized-mode owner."""


def regularized_transverse_potential(q,f2,f3,f4,*,model='handy-gaussian',beta=None,
                                      damping_radius=None,wall_scale=6.,wall_height_cm=10000.,wall_degree=8):
    from matrix_dvr.regularized_modes import regularized_transverse_potential as owner
    return owner(q,f2,f3,f4,model=model,beta=beta,damping_radius=damping_radius,
                 wall_scale=wall_scale,wall_height_cm=wall_height_cm,wall_degree=wall_degree)


def regularized_mode_levels(frequency_cm,f3_cm,f4_cm,*,max_quanta,grid_points=240,
                              half_width=8.,fundamental_anchor_cm=None,**potential_controls):
    from matrix_dvr.regularized_modes import regularized_mode_levels as owner
    return owner(frequency_cm,f3_cm,f4_cm,max_quanta=max_quanta,grid_points=grid_points,
                 half_width=half_width,fundamental_anchor_cm=fundamental_anchor_cm,**potential_controls)


__all__ = ['regularized_transverse_potential', 'regularized_mode_levels']
