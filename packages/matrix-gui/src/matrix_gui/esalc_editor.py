"""Build inputs for the shared Keymaker MRCC and LINK coordinate editor."""

from __future__ import annotations

import base64
from io import BytesIO
import math
import re
from zipfile import ZIP_DEFLATED, ZipFile

try:
    from .coordinate_syntax import parse_coordinate_input, scan_point_count
except ModuleNotFoundError as exc:
    if exc.name != f"{__package__}.coordinate_syntax":
        raise
    from matrix_smith.coordinate_syntax import parse_coordinate_input, scan_point_count


def prepare_esalc_input(payload: dict) -> dict:
    engine = payload.get("engine")
    if engine not in ("mrcc", "link"):
        raise ValueError("Select MRCC or LINK.")
    xyz = str(payload.get("xyz", "")).lstrip("\r\n")
    title, atoms = _xyz(xyz)
    try:
        charge = int(str(payload.get("charge", 0)))
        multiplicity = int(str(payload.get("multiplicity", 1)))
    except ValueError as exc:
        raise ValueError("Charge and multiplicity must be integers.") from exc
    if multiplicity < 1:
        raise ValueError("Multiplicity must be at least 1.")

    method, basis = (str(payload.get(key, "")).strip() for key in ("method", "basis"))
    if not all(re.fullmatch(r"[A-Za-z0-9+*(),._-]{1,80}", value) for value in (method, basis)):
        raise ValueError("Enter a method and basis, each on one line.")
    coordinates = str(payload.get("coordinates", "")).strip()
    actions = parse_coordinate_input(coordinates, len(atoms)) if coordinates else ()
    points = scan_point_count(actions)

    hessian_file = None
    if engine == "mrcc":
        symmetry = payload.get("symmetry", "off")
        hessian = payload.get("hessian", "link")
        job = payload.get("job", "minimum")
        if symmetry not in ("off", "auto") or hessian not in ("link", "lindh"):
            raise ValueError("Invalid MRCC symmetry or Hessian option.")
        if job not in ("minimum", "native_minimum", "ts", "energy", "freq", "esalc_freq"):
            raise ValueError("Invalid MRCC calculation type.")
        if actions and job not in ("minimum", "ts", "esalc_freq"):
            raise ValueError("Constraints require an ESALC calculation.")
        if points and job != "minimum":
            raise ValueError("Relaxed scans require an ESALC minimum optimization.")
        name = "MINP"
        deck = [f"calc={method}", f"basis={basis}", f"charge={charge}", f"mult={multiplicity}"]
        if job in ("minimum", "native_minimum", "ts"):
            deck.append("gopt=full")
        if job in ("minimum", "ts", "esalc_freq"):
            deck.extend(("coord_sys=esalc", f"opt_symm={symmetry}"))
        if job == "minimum":
            deck.extend(("optalg=bfgs", "esalc_min_step=link", f"hessian={hessian}"))
        if job == "ts":
            hessian_file = str(payload.get("hessian_file", "")).strip()
            if not hessian_file:
                raise ValueError("Upload a Cartesian HESSIAN file for the transition-state search.")
            deck.extend(("optalg=ef", "tsmode=1", "hessian=read"))
        if job in ("freq", "esalc_freq"):
            deck.append("freq=esalc" if job == "esalc_freq" else "freq=on")
        reserved = {line.partition("=")[0].casefold() for line in deck} | {"geom", "unit"}
        for line in str(payload.get("keywords", "")).splitlines():
            if not line.strip():
                continue
            key, sep, value = line.strip().partition("=")
            if (not sep or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", key) or not value.strip()
                    or key.casefold() in reserved):
                raise ValueError(f"Invalid or duplicate additional MRCC keyword: {key}")
            reserved.add(key.casefold())
            deck.append(line.strip())
        deck.extend(("unit=angs", "geom=xyz", str(len(atoms)), title, *atoms))
        command = "esalc_scan" if points else "dmrcc"
    else:
        backend = payload.get("backend", "pyscf")
        if backend not in ("pyscf", "gdv", "mrcc"):
            raise ValueError("Invalid LINK backend.")
        name = "LINK.inp"
        deck = [f"%Backend={backend}", "%StationaryPoint=minimum"]
        if actions and not points:
            deck.append("%Constraints=ESALC.CONSTRAINTS")
        deck.extend((f"# Opt {method}/{basis}", "", title, "", f"{charge} {multiplicity}", *atoms, ""))
        command = (
            "python -m matrix_link.gic_scan LINK.inp ESALC.CONSTRAINTS --out scan"
            if points else "matrix link optimize-input LINK.inp --run-dir optimization"
        )

    files = {name: "\n".join(deck) + "\n"}
    if hessian_file:
        files["HESSIAN"] = hessian_file + "\n"
    if coordinates:
        files["ESALC.CONSTRAINTS"] = coordinates + "\n"
    blob = BytesIO()
    with ZipFile(blob, "w", ZIP_DEFLATED) as archive:
        for filename, contents in files.items():
            archive.writestr(filename, contents)
    return {
        "files": files, "bundle": base64.b64encode(blob.getvalue()).decode("ascii"),
        "scan_points": points, "constraints": len(actions), "command": command,
    }


def _xyz(text: str) -> tuple[str, list[str]]:
    lines = text.splitlines()
    if len(lines) < 3 or not re.fullmatch(r"[1-9][0-9]*", lines[0].strip()):
        raise ValueError("Upload an XYZ with an atom count, comment and coordinates in ångströms.")
    count = int(lines[0])
    rows = [line.split() for line in lines[2:] if line.strip()]
    if len(rows) != count:
        raise ValueError(f"The XYZ declares {count} atoms and contains {len(rows)} atom rows.")
    atoms = []
    for index, row in enumerate(rows, 1):
        try:
            if len(row) != 4 or not re.fullmatch("[A-Za-z]{1,3}", row[0]):
                raise ValueError("expected element and three Cartesian values")
            xyz = tuple(float(value.replace("D", "e").replace("d", "e")) for value in row[1:])
            if not all(map(math.isfinite, xyz)):
                raise ValueError("nonfinite coordinate")
        except ValueError as exc:
            raise ValueError(f"Invalid XYZ row for atom {index}.") from exc
        atoms.append(f"{row[0].capitalize()} " + " ".join(f"{value:.15g}" for value in xyz))
    return lines[1].strip() or "Keymaker ESALC optimization", atoms
