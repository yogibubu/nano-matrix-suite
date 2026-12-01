#!/usr/bin/env python3
"""Extract the complete published CH3SH RAM36 parameter table from arXiv TeX."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import re
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY / "packages/matrix-rovib/src"))

from matrix_rovib import (  # noqa: E402
    RAM36_CS_AB,
    RAM36OperatorContribution,
    RAM36OperatorParameter,
)
from matrix_rovib.ram import CM1_TO_MHZ  # noqa: E402


Exponent = tuple[int, int, int, int, int, int, int]
Polynomial = dict[Exponent, float]
ZERO: Exponent = (0, 0, 0, 0, 0, 0, 0)


def _add(left: Polynomial, right: Polynomial, scale: float = 1.0) -> Polynomial:
    result = defaultdict(float, left)
    for exponent, value in right.items():
        result[exponent] += scale * value
    return {key: value for key, value in result.items() if abs(value) > 1.0e-15}


def _multiply(left: Polynomial, right: Polynomial) -> Polynomial:
    result: defaultdict[Exponent, float] = defaultdict(float)
    for a, avalue in left.items():
        for b, bvalue in right.items():
            exponent = tuple(x + y for x, y in zip(a, b, strict=True))
            if exponent[5] and exponent[6]:
                raise ValueError("RAM36 table expression mixes sine and cosine harmonics")
            result[exponent] += avalue * bvalue
    return dict(result)


def _tokens(operator: str) -> list[str]:
    text = operator.strip().strip("$").replace(" ", "")
    text = text.replace("\\alpha", "a").replace("sin", "\\sin")
    text = text.replace("\\\\sin", "\\sin")
    text = text.replace("(1/2)", "")
    text = re.sub(r"p\^(\d+)_\{?a\}?", lambda match: f"M{match.group(1)}", text)
    text = re.sub(r"p_\{?a\}?\^(\d+)", lambda match: f"M{match.group(1)}", text)
    text = re.sub(r"p_\{?a\}?", "M1", text)
    for axis, token in (("a", "A"), ("b", "B"), ("c", "C")):
        text = re.sub(
            rf"P_{axis}\^(\d+)", lambda match, token=token: f"{token}{match.group(1)}", text
        )
        text = text.replace(f"P_{axis}", f"{token}1")
    text = re.sub(
        r"P\^(\d+)",
        lambda match: f"T{int(match.group(1)) // 2}"
        if int(match.group(1)) % 2 == 0
        else (_ for _ in ()).throw(ValueError("RAM36 table contains odd P power")),
        text,
    )
    text = re.sub(r"\\cos(\d+)a", lambda match: f"X{int(match.group(1)) // 3}", text)
    text = re.sub(r"\\sin(\d+)a", lambda match: f"Y{int(match.group(1)) // 3}", text)
    text = text.replace("{,}", "*").replace("\\{", "(").replace("\\}", ")")
    raw = re.findall(r"[TABCMXY]\d+|1|[()+*\-]", text)
    if "".join(raw) != text:
        raise ValueError(f"unsupported RAM36 operator syntax after normalization: {text}")
    output: list[str] = []
    for token in raw:
        if output and (output[-1] == ")" or output[-1][0] in "TABCMXY" or output[-1] == "1"):
            if token == "(" or token[0] in "TABCMXY" or token == "1":
                output.append("*")
        output.append(token)
    return output


def _parse_polynomial(operator: str) -> Polynomial:
    tokens = _tokens(operator)
    position = 0

    def expression() -> Polynomial:
        nonlocal position
        value = product()
        while position < len(tokens) and tokens[position] in ("+", "-"):
            operation = tokens[position]
            position += 1
            value = _add(value, product(), 1.0 if operation == "+" else -1.0)
        return value

    def product() -> Polynomial:
        nonlocal position
        value = atom()
        while position < len(tokens) and tokens[position] == "*":
            position += 1
            value = _multiply(value, atom())
        return value

    def atom() -> Polynomial:
        nonlocal position
        if position >= len(tokens):
            raise ValueError("incomplete RAM36 expression")
        token = tokens[position]
        position += 1
        if token == "(":
            value = expression()
            if position >= len(tokens) or tokens[position] != ")":
                raise ValueError("unbalanced RAM36 expression")
            position += 1
            return value
        if token == "1":
            return {ZERO: 1.0}
        if token[0] not in "TABCMXY":
            raise ValueError(f"unexpected RAM36 token: {token}")
        exponent = [0] * 7
        exponent["TABCMXY".index(token[0])] = int(token[1:])
        return {tuple(exponent): 1.0}

    result = expression()
    if position != len(tokens):
        raise ValueError(f"unconsumed RAM36 expression tokens: {tokens[position:]}")
    return result


def _number(value: str) -> tuple[float, float]:
    text = value.strip().strip("$").replace(" ", "")
    match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\((\d+)\)(?:\\times10\^\{([+-]?\d+)\})?", text)
    if match is None:
        raise ValueError(f"unsupported RAM36 number: {value}")
    mantissa, uncertainty_digits, exponent = match.groups()
    power = int(exponent or 0)
    decimals = len(mantissa.partition(".")[2])
    return float(mantissa) * 10.0**power, int(uncertainty_digits) * 10.0 ** (power - decimals)


def _name(parameter: str) -> str:
    text = parameter.strip().strip("$")
    text = text.replace("(1/2)", "half_")
    if text.startswith("-"):
        text = "minus_" + text[1:]
    elif text.startswith("2"):
        text = "two_" + text[1:]
    replacements = {
        "\\rho": "rho",
        "\\Delta": "Delta",
        "\\delta": "delta",
        "\\Phi": "Phi",
        "\\phi": "phi",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def _rows(tex: str) -> list[dict[str, object]]:
    start = tex.index("Fit parameters of the RAM Hamiltonian")
    end = tex.index("\\end{longtable}", start)
    result = []
    for line in tex[start:end].splitlines():
        if "&" not in line or "\\\\" not in line or not line.lstrip().startswith("$"):
            continue
        columns = [value.strip() for value in line.split("&")]
        if len(columns) < 4 or "Operator" in columns[1]:
            continue
        order_match = re.fullmatch(r"\$(\d+)_\{(\d+),(\d+)\}\$", columns[0])
        if order_match is None:
            raise ValueError(f"unsupported RAM36 order label: {columns[0]}")
        value, uncertainty = _number(columns[3].removesuffix(r"\\").strip())
        polynomial = _parse_polynomial(columns[1])
        contributions = tuple(
            RAM36OperatorContribution(multiplier=multiplier, **dict(zip("knpqrst", exponent)))
            for exponent, multiplier in sorted(polynomial.items())
        )
        total_order, torsional_order, rotational_order = map(int, order_match.groups())
        derived_orders = {
            2 * item.k + item.n + item.p + item.q + item.r + 2 * (item.s or item.t)
            for item in contributions
        }
        if max(derived_orders) != total_order or any(order > total_order for order in derived_orders):
            raise ValueError(
                f"operator order mismatch for {columns[1]}: {derived_orders} != {total_order}"
            )
        parameter_name = _name(columns[2])
        parameter = RAM36OperatorParameter(
            name=parameter_name,
            value_MHz=value if parameter_name == "rho" else value * CM1_TO_MHZ,
            contributions=contributions,
            source_operator=columns[1].strip().strip("$"),
        )
        result.append(
            {
                "order": {
                    "total": total_order,
                    "torsional": torsional_order,
                    "rotational": rotational_order,
                },
                "parameter_latex": columns[2].strip().strip("$"),
                "value_cm-1": value,
                "uncertainty_cm-1": uncertainty,
                "coefficient_units": "dimensionless" if parameter_name == "rho" else "cm-1",
                "symmetry_allowed_Cs_ab": parameter.allowed_by(RAM36_CS_AB),
                "name": parameter.name,
                "source_operator": parameter.source_operator,
                "contributions": [asdict(item) for item in contributions],
            }
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "parameters_2019.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = ROOT / "source/CH332SH_article_11.tex"
    rows = _rows(source.read_text(encoding="utf-8"))
    by_name = {str(row["name"]): row for row in rows}
    base = {
        "F": by_name["F"]["value_cm-1"],
        "V3": 2.0 * float(by_name["half_V_3"]["value_cm-1"]),
        "rho": -float(by_name["rho"]["value_cm-1"]),
        "A": by_name["A"]["value_cm-1"],
        "B": by_name["B"]["value_cm-1"],
        "C": by_name["C"]["value_cm-1"],
        "D_ab": 0.5 * float(by_name["two_D_ab"]["value_cm-1"]),
        "k4": by_name["F_m"]["value_cm-1"],
        "V6": 2.0 * float(by_name["half_V_6"]["value_cm-1"]),
        "torsional_symmetry_order": 3,
    }
    core_names = {"F", "half_V_3", "rho", "A", "B", "C", "two_D_ab", "F_m", "half_V_6"}
    higher_parameters = []
    for row in rows:
        if row["name"] in core_names:
            continue
        higher_parameters.append(
            RAM36OperatorParameter(
                name=str(row["name"]),
                value_MHz=float(row["value_cm-1"]) * CM1_TO_MHZ,
                contributions=tuple(
                    RAM36OperatorContribution(**item) for item in row["contributions"]
                ),
                source_operator=str(row["source_operator"]),
            ).to_dict()
        )
    acceptance = {
        "published_parameter_count": len(rows) == 124,
        "unique_parameter_names": len({row["name"] for row in rows}) == len(rows),
        "all_operators_parsed": all(row["contributions"] for row in rows),
        "all_terms_Cs_allowed": all(row["symmetry_allowed_Cs_ab"] for row in rows),
        "maximum_order_12": max(int(row["order"]["total"]) for row in rows) == 12,
        "LOCK_core_plus_higher_count": len(base) - 1 + len(higher_parameters) == 124,
    }
    payload = {
        "schema": "matrix.lock.ch3sh_ram36_parameters.v1",
        "source": "Zakharenko et al. 2019, Appendix Table A.1",
        "doi": "10.1051/0004-6361/201935759",
        "units": {"spectroscopic_parameters": "cm-1", "rho": "dimensionless"},
        "LOCK_model": {
            "rho_sign_convention": "source F(p+rho*Pa)^2 mapped to LOCK F(p-rho*Pa)^2",
            "base_parameters_cm-1": base,
            "higher_order_parameters": higher_parameters,
        },
        "parameters": rows,
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"CH3SH RAM36 parameters: {len(rows)} parsed; "
        f"{sum(acceptance.values())}/{len(acceptance)} gates passed"
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
