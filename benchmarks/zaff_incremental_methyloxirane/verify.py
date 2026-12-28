"""Oracle verification of incremental primitive ZAFF against an archived molecular field."""
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations, product
from math import factorial
from pathlib import Path
import json
import socket
import sys

import numpy as np

from matrix_architect.incremental_internal import run_incremental_internal_protocol, REQUEST_SCHEMA
from matrix_zaff.incremental import IncrementalPotential, InternalCoordinate

BOHR_TO_ANGSTROM=.529177210903
CM_PER_HARTREE=219474.6313705


def main():
    if socket.gethostname()!="oracle.sns.it":
        raise RuntimeError("Run the molecular validation on Oracle")
    source=Path(sys.argv[1])
    directory=Path(sys.argv[2])
    directory.mkdir(parents=True,exist_ok=True)
    archive=np.load(source)
    bonds=((0,3),(0,4),(1,5),(6,7),(6,8),(6,9))
    r0=np.array([np.linalg.norm(archive["xyz_bohr"][a]-archive["xyz_bohr"][b])*BOHR_TO_ANGSTROM
                 for a,b in bonds])
    f2,f3,f4=[archive[f"f{k}"][(slice(0,6),)*k] for k in (2,3,4)]
    diagonal=np.array([[field[(i,)*k] for k,field in zip((2,3,4),(f2,f3,f4))] for i in range(6)])
    profiles=[]
    for i in range(6):
        c2=f2[i,i]*r0[i]**2/2
        c3=f3[i,i,i]*r0[i]**3/6+2*c2
        c4=f4[i,i,i,i]*r0[i]**4/24-3*c2+3*c3
        a=3*c3/(4*c2)
        b=(2*c4/c2-a*a)/2
        derivative=np.polynomial.polynomial.polymul([1.,a,b],[1.,a,b])
        derivative[-1]+=.001
        profiles.append(np.r_[0.,0.,2*c2*derivative/np.arange(2,7)])

    def energy_gradient(r):
        dq=np.asarray(r)-r0
        value=.5*np.einsum("ij,i,j",f2,dq,dq)+np.einsum("ijk,i,j,k",f3,dq,dq,dq)/6
        value+=np.einsum("ijkl,i,j,k,l",f4,dq,dq,dq,dq)/24
        grad=f2@dq+np.einsum("ijk,j,k->i",f3,dq,dq)/2+np.einsum("ijkl,j,k,l->i",f4,dq,dq,dq)/6
        for i in range(6):
            x=1-r0[i]/r[i]
            c=profiles[i]
            radial=np.polynomial.polynomial.polyval(x,c)
            slope=np.polynomial.polynomial.polyval(x,np.arange(1,len(c))*c[1:])*r0[i]/r[i]**2
            value+=radial-sum(diagonal[i,k-2]*dq[i]**k/factorial(k) for k in (2,3,4))
            grad[i]+=slope-sum(diagonal[i,k-2]*dq[i]**(k-1)/factorial(k-1) for k in (2,3,4))
        return float(value),grad

    axes=tuple(InternalCoordinate(f"R({a+1},{b+1})","inverse_distance",float(ref),
                    (float(ref-.05),float(ref+.05)),degree=6,scale=1/float(ref),
                    switch=(float(ref+.06),float(ref+.8)))
               for ref,(a,b) in zip(r0,bonds,strict=True))
    cuts,controls=[],[]
    rng=np.random.default_rng(9073)
    for order in (1,2,3):
        for support in combinations(range(6),order):
            points=9 if order==1 else 7
            offsets=np.array(list(product(np.linspace(-.05,.05,points),repeat=order)))
            values=offsets+r0[list(support)]
            full=np.broadcast_to(r0,(len(values),6)).copy()
            full[:,support]=values
            energies=[energy_gradient(r)[0] for r in full]
            cuts.append(dict(coordinates=list(support),values=values.tolist(),energies=energies))
            for _ in range(3):
                q=r0.copy()
                q[list(support)]+=rng.uniform(-.048,.048,len(support))
                e,g=energy_gradient(q)
                controls.append(dict(values=q.tolist(),energy=e,gradient=g.tolist()))
    for _ in range(40):
        q=r0+rng.uniform(-.045,.045,6)
        e,g=energy_gradient(q)
        controls.append(dict(values=q.tolist(),energy=e,gradient=g.tolist()))
    request=dict(schema=REQUEST_SCHEMA,coordinates=[asdict(c) for c in axes],
                 energy_reference=0.,cuts=cuts,controls=controls,permutation_generators=[],
                 source_sha256=sha256(source.read_bytes()).hexdigest(),
                 source_description="Archived B3LYP/6-31G(d) mixed curvilinear quartic with diagonal inverse-distance completion; six individual C-H distances in angstrom",
                 maximum_total_degree=6,maximum_parameters=1000,maximum_samples=10000,
                 condition_limit=1e8,energy_tolerance_hartree=2e-6,
                 gradient_tolerance_hartree_per_unit=2e-4,
                 output_path=str((directory/"potential.json").resolve()))
    (directory/"request.json").write_text(json.dumps(request,indent=2)+"\n")
    result=run_incremental_internal_protocol(request)
    model=IncrementalPotential.from_dict(result["potential"])
    source_pair=max(abs(f2[i,j]) for i,j in combinations(range(6),2))
    fit_pair=max(abs(model.hessian(r0)[i,j]) for i,j in combinations(range(6),2))
    restored=IncrementalPotential.from_dict(json.loads((directory/"potential.json").read_text())["potential"])
    roundtrip=max(abs(restored.energy(c["values"])-model.energy(c["values"])) for c in controls)
    details=dict(host=socket.gethostname(),source=request["source_description"],
                 source_sha256=request["source_sha256"],coordinates=[c.identifier for c in axes],
                 coordinate_unit="angstrom",symmetry="C1",equivalent_coordinate_orbits=[],
                 parameter_counts=[row["parameters"] for row in result["stages"]],
                 fit_points=sum(len(c["energies"]) for c in cuts),control_points=len(controls),
                 maximum_energy_error_cm=result["validation"]["maximum_energy_error_hartree"]*CM_PER_HARTREE,
                 validation=result["validation"],maximum_cross_curvature_source=source_pair,
                 maximum_cross_curvature_fit=fit_pair,roundtrip_energy_error_hartree=roundtrip,
                 radial_limits_hartree=model.radial_limits(),stages=result["stages"])
    assert source_pair>0 and fit_pair>0
    assert roundtrip<1e-14
    (directory/"summary.json").write_text(json.dumps(details,indent=2)+"\n")
    print(json.dumps(details,indent=2),flush=True)


if __name__=="__main__":
    main()
