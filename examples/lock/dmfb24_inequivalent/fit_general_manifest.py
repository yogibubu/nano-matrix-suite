#!/usr/bin/env python3
"""Reproducible Table 4 benchmark through LOCK's general operator manifest."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from belgi_model import CM1_TO_MHZ, published_parameters
from fit_hamiltonian import _selector
from matrix_rovib import fit_lam_assigned_spectrum, ram_multi_top_surface, solve_lam_rotation
from matrix_rovib.general_lam_operator import GeneralLAMOperatorManifest, GeneralLAMOperatorTerm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def build_model(grid=39):
    """Translate published data into generic words; keep kinetic F1,F2 fixed."""
    p = published_parameters()
    seed = json.loads((HERE / "source/belgi_parameters.json").read_text())
    source = seed["parameters"]
    # The reference DVR contains only the quadratic geometric core. All
    # effective corrections and fitted displacements are explicit manifest terms.
    surface = ram_multi_top_surface(replace(
        p, rotation_couplings=(), p2_rotation_couplings=(),
        p1_rotation_cubic_couplings=(), p1_rotation_anticommutator_couplings=(),
        quartic_distortion_MHz=(0.0,) * 5,
    ), grid_sizes=(grid, grid))
    values, terms, variables, predicates = {}, [], [], []
    metadata = {}

    def register(name, initial, scale, *, base=0.0, sigma=None, lower=None, upper=None):
        values[name] = initial
        item = {"name": name, "path": "operator." + name,
                "initial": initial, "scale": scale}
        if sigma is not None:
            item["prior"] = {"value": initial, "sigma": sigma}
        if lower is not None: item["lower"] = lower
        if upper is not None: item["upper"] = upper
        variables.append(item)
        metadata[name] = {"baseline_MHz": base, "initial_coefficient_MHz": initial}

    def term(name, prefactor=1.0, *, mw=(), rw=(), h=(0, 0), f=("constant", "constant")):
        terms.append(GeneralLAMOperatorTerm(
            label=f"{name}.{len(terms)}", parameter=name, prefactor=prefactor,
            harmonics=h, functions=f, momentum_axes=mw, rotation_word=rw,
        ))

    # Core changes are represented relative to the reference contraction.
    # This is a variational projection, subsequently checked at larger retention.
    for axis, name in enumerate(("dA", "dB", "dC")):
        base = source[("A_MHz", "B_MHz", "C_MHz")[axis]]
        register(name, 0.0, 5.0, base=base, lower=-150.0, upper=150.0)
        term(name, rw=(axis, axis))
        target = seed["qm_seed"][("A_MHz", "B_MHz", "C_MHz")[axis]] - base
        predicates.append({"path": "operator." + name, "value": target,
            "sigma": 0.002 * base, "source": seed["qm_seed"]["method"]})
    for axis in range(2):
        h = (3, 0) if axis == 0 else (0, 3)
        f = ("one_minus_cos", "constant") if axis == 0 else ("constant", "one_minus_cos")
        base = source[f"V3{axis+1}_cm-1"] * CM1_TO_MHZ
        name = f"dV3{axis+1}"
        register(name, 0.0, 0.1*base, base=base, lower=-0.7*base, upper=base)
        term(name, 0.5, h=h, f=f)
        predicates.append({"path": "operator." + name,
            "value": (seed["qm_seed"][f"V3{axis+1}_cm-1"] * CM1_TO_MHZ - base),
            "sigma": (20.0 if axis == 0 else 3.0) * CM1_TO_MHZ,
            "source": seed["qm_seed"]["method"]})
        for component, rotation_axis in (("q",0),("r",1)):
            base=source[f"{component}{axis+1}_GHz"]*1000.0
            name=f"d{component}{axis+1}"
            register(name,0.0,0.01*abs(base),base=base,sigma=0.2*abs(base),lower=-0.5*abs(base),upper=0.5*abs(base))
            term(name,mw=(axis,),rw=(rotation_axis,))
    base=source["V12C_cm-1"]*CM1_TO_MHZ
    register("dV12C",0.0,CM1_TO_MHZ,base=base,lower=-5*CM1_TO_MHZ,upper=5*CM1_TO_MHZ)
    term("dV12C",h=(3,3),f=("one_minus_cos","one_minus_cos"))
    predicates.append({"path":"operator.dV12C","value":seed["qm_seed"]["V12C_cm-1"]*CM1_TO_MHZ-base,
        "sigma":CM1_TO_MHZ,"source":seed["qm_seed"]["method"]})
    register("dF12",0.0,100.0,base=source["F12_cm-1"]*CM1_TO_MHZ,sigma=500.0,lower=-1000.0,upper=1000.0)
    term("dF12",mw=(0,1))

    for name,key,words in (
        ("DeltaJ","DeltaJ_kHz",[(a,a,b,b) for a in range(3) for b in range(3)]),
        ("DeltaJK","DeltaJK_kHz",[(a,a,0,0) for a in range(3)]),
        ("DeltaK","DeltaK_kHz",[(0,0,0,0)]),
    ):
        value=source[key]*1e-3
        register(name,value,max(abs(value),1e-5),sigma=100*max(abs(value),1e-5))
        for word in words: term(name,-1.0,rw=word)

    for axis in range(2):
        h=(3,0) if axis==0 else (0,3)
        f=("one_minus_cos","constant") if axis==0 else ("constant","one_minus_cos")
        for label in ("J","K","BC"):
            name=f"V3{axis+1}{label}"
            key=f"V3{axis+1}{label}_"+("GHz" if axis==0 else "MHz")
            value=source[key]*(1000.0 if axis==0 else 1.0)
            register(name,value,max(abs(value),0.01),sigma=100*max(abs(value),0.01))
            if label=="J":
                for a in range(3): term(name,0.5,rw=(a,a),h=h,f=f)
            elif label=="K": term(name,0.5,rw=(0,0),h=h,f=f)
            else:
                term(name,0.5,rw=(1,1),h=h,f=f)
                term(name,-0.5,rw=(2,2),h=h,f=f)
        for name,key,rotation in ((f"f{axis+1}K",f"f{axis+1}K_MHz",(0,0)),(f"B{axis+1}",f"B{axis+1}_MHz",(1,1))):
            value=source[key]; register(name,value,max(abs(value),0.01),sigma=100*max(abs(value),0.01))
            term(name,mw=(axis,axis),rw=rotation)
    for name,key,axis in (("q1J","q1J_kHz",0),("r1J","r1J_kHz",1)):
        value=source[key]*1e-3; register(name,value,abs(value),sigma=100*abs(value))
        for a in range(3): term(name,mw=(0,),rw=(axis,a,a))
    for name,key,word in (("q1K","q1K_MHz",(0,0,0)),("r1K","r1K_MHz",(0,0,1))):
        value=source[key]; register(name,value,abs(value),sigma=100*abs(value))
        term(name,mw=(0,),rw=word)
    register("V32AB",source["V32AB_MHz"],1.0,sigma=100.0)
    term("V32AB",rw=(0,1),h=(0,3),f=("constant","one_minus_cos"))
    register("V12CK",source["V12CK_GHz"]*1000.,10.0,sigma=1000.0)
    term("V12CK",rw=(0,0),h=(3,3),f=("one_minus_cos","one_minus_cos"))
    manifest=GeneralLAMOperatorManifest(values,tuple(terms))
    return surface,manifest,variables,predicates,metadata


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--grid",type=int,default=39)
    parser.add_argument("--lam-states",type=int,default=81)
    parser.add_argument("--max-nfev",type=int,default=80)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--x-scale",choices=("variables", "jac"),default="variables")
    parser.add_argument("--output",type=Path,default=ROOT/"docs/reports/lock_dmfb24_general_manifest_fit_20261019.json")
    args=parser.parse_args()
    surface,manifest,variables,predicates,metadata=build_model(args.grid)
    previous = None
    if args.resume:
        previous=json.loads(args.resume.read_text())
        fitted={row["path"]:row["value"] for row in previous["variables"]}
        for variable in variables: variable["initial"]=fitted[variable["path"]]
    rows=list(csv.DictReader((HERE/"source/dmfb24_885_lines.csv").open()))
    started=time.perf_counter()
    with threadpool_limits(limits=1):
        reference=solve_lam_rotation(surface,j_values=range(13),lam_state_count=args.lam_states,
            level_count=200,operator_manifest=manifest,workers=args.workers)
        observations=[{"label":r["line_id"],"role":r["role"],"frequency_MHz":float(r["observed_MHz"]),
            "uncertainty_MHz":float(r["uncertainty_MHz"]),"lower":_selector(reference,r,"lower"),
            "upper":_selector(reference,r,"upper")} for r in rows]
        if previous is not None and "observations" in previous:
            observations = previous["observations"]
            old_states = int(previous.get("lam_states", 81))
            if old_states != args.lam_states:
                from matrix_rovib.lam_fit import track_lam_rotation_states
                parameters = {v["path"].removeprefix("operator."):v["initial"] for v in variables}
                old = solve_lam_rotation(surface,j_values=range(13),lam_state_count=old_states,
                    level_count=200,operator_manifest=manifest,operator_parameters_MHz=parameters,workers=args.workers)
                current = solve_lam_rotation(surface,j_values=range(13),lam_state_count=args.lam_states,
                    level_count=200,operator_manifest=manifest,operator_parameters_MHz=parameters,workers=args.workers)
                prefix={J:range(1+max((item[side]["reference_index"] for item in observations
                    for side in ("lower","upper") if item[side]["J"]==J), default=-1)) for J in old.blocks}
                mappings, diagnostic = track_lam_rotation_states(old,current,diagnostic_indices=prefix)
                if diagnostic["minimum_principal_overlap"] < 0.7:
                    raise ValueError("checkpoint states are not resolved in the enlarged contraction")
                for item in observations:
                    for side in ("lower","upper"):
                        s=item[side];s["reference_index"]=mappings[s["J"]][s["reference_index"]]
        elif previous is not None:
            # Older checkpoints did not retain continued level indices.
            # Recover them by the same overlap criterion before resuming.
            from matrix_rovib.lam_fit import _overlap_mappings
            current = solve_lam_rotation(
                surface, j_values=range(13), lam_state_count=args.lam_states,
                level_count=200, operator_manifest=manifest,
                operator_parameters_MHz={v["path"].removeprefix("operator."):v["initial"] for v in variables},
                lam_basis=reference.basis, workers=args.workers,
            )
            prefix={J:range(1+max((item[side]["reference_index"] for item in observations
                for side in ("lower","upper") if item[side]["J"]==J), default=-1)) for J in reference.blocks}
            mappings, diagnostic = _overlap_mappings(
                {J:(block.energies_MHz,block.vectors) for J,block in reference.blocks.items()},
                {J:(block.energies_MHz,block.vectors) for J,block in current.blocks.items()},
                diagnostic_indices=prefix,
            )
            if diagnostic["minimum_principal_overlap"] < 0.7:
                raise ValueError("legacy checkpoint requires continued state assignments")
            for item in observations:
                for side in ("lower","upper"):
                    s=item[side]; s["reference_index"]=mappings[s["J"]][s["reference_index"]]
        request={"schema":"matrix.lock.lam_spectral_fit.v1","operator_manifest":manifest.to_dict(),
            "lam_states":args.lam_states,"levels_per_j":200,"variables":variables,
            "predicates":predicates,"observations":observations,
            "options":{"jacobian_scheme":"analytic","tracking":"overlap",
                "tracking_minimum_principal_overlap":0.7,"tracking_max_steps":16,
                "basis_response_states":0,"workers":args.workers,"jacobian_workers":1,
                "block_workers":args.workers,"max_nfev":args.max_nfev,"loss":"linear",
                "cache_size":2,"checkpoint_path":str(args.output.with_suffix(".checkpoint.json")),
                "x_scale":args.x_scale,
                "verbose":2}}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.with_suffix(".request.json").write_text(json.dumps(request,indent=2)+"\n")
        print(json.dumps({"parameters":len(variables),"terms":len(manifest.terms),"grid":args.grid,
            "lam_states":args.lam_states,"preparation_seconds":time.perf_counter()-started}),flush=True)
        result=fit_lam_assigned_spectrum(surface,request)
    payload=result.to_dict()
    residual=np.asarray([item["calculated_minus_observed_MHz"] for item in payload["comparisons"]])
    payload["benchmark"]={"system":"2,4-dimethylfluorobenzene","line_count":len(rows),
        "grid_sizes":[args.grid]*2,"lam_states":args.lam_states,"doi":"10.1039/D3CP04748B",
        "source_sha256":hashlib.sha256((HERE/"source/dmfb24_885_lines.csv").read_bytes()).hexdigest(),
        "all_line_rms_MHz":float(np.sqrt(np.mean(residual**2))),
        "by_species_rms_MHz":{sp:float(np.sqrt(np.mean(residual[[i for i,r in enumerate(rows) if r["species"]==sp]]**2))) for sp in sorted({r["species"] for r in rows})},
        "wall_seconds":time.perf_counter()-started,"resumed_from":str(args.resume) if args.resume else None,
        "published_BELGI_rms_MHz":0.0045,"published_XIAM_rms_MHz":0.5491,
        "parameter_baselines":metadata,"qualification":"not_equivalent"}
    args.output.write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps({"status":payload["status"],"metrics":payload["metrics"],"benchmark":payload["benchmark"]},indent=2),flush=True)


if __name__=="__main__": main()
