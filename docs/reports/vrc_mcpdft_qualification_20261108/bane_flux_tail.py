"""Bound the omitted J flux using the caller's frozen BANE surface/context."""
import json
from pathlib import Path

import numpy as np
from matrix_kinetics.vrc_resolved import resolved_surface_flux, thermal_resolved_statistics


def bound_flux_tail(*, base, engine, surface, binding, temperatures, interaction):
    """Write the fixed-surface upper bound without reconstructing a model."""
    base=Path(base)
    temps=temperatures
    f=interaction
    r=resolved_surface_flux(engine,surface,np.arange(0.,12000.1,20.),np.arange(301,1001),reference='fixed-surface-upper-bound-on-variational-J-tail',seed=393617,power=12,replicates=4,shell_order=3,angular_sampling='balanced-inertia');a=thermal_resolved_statistics(r,*binding.fragments,temps)
    report=dict(potential_id=f.potential_id,temperature_K=temps,tail=a,largest_J_shell_value=float(abs(r.crp[-1]).max()),scope='upper bound from the fixed 5.5 A surface on omitted variational J=301..1000 flux')
    (base/'capture_J_tail_bound.json').write_text(json.dumps(report,indent=2,default=lambda v:v.tolist()if isinstance(v,np.ndarray)else v.item()));print(report,flush=True)
    return report


if __name__ == "__main__":
    raise SystemExit("Call bound_flux_tail with an explicit frozen context")
