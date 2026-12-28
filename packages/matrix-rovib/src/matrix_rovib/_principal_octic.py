"""Principal Watson centrifugal distortion in rectilinear normal coordinates.

The molecular sums and rational angular maps implement the equations documented
by the archived principal-octic study of 6 December 2026. All evaluation uses
Python and NumPy. The maps are data, evaluated without a rotational linear solve.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from functools import lru_cache
from importlib.resources import files
from itertools import product
import json

import numpy as np



def _add(target, polynomial, scale=1.0):
    if scale:
        for index, value in polynomial.items():
            coefficient = target.get(index, 0.0) + scale * value
            if coefficient:
                target[index] = coefficient
            else:
                target.pop(index, None)


def _multiply(first, second):
    result = defaultdict(float)
    for u, a in first.items():
        for v, b in second.items():
            result[tuple(x+y for x, y in zip(u, v, strict=True))] += a*b
    return {monomial: value for monomial, value in result.items() if value}


def _bracket(first, second):
    result = defaultdict(float)
    for u, x in first.items():
        for v, y in second.items():
            for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                factor = u[b]*v[a] - u[a]*v[b]
                if factor:
                    powers = [u[i]+v[i] for i in range(3)]
                    powers[a] -= 1
                    powers[b] -= 1
                    powers[c] += 1
                    result[tuple(powers)] += factor*x*y
    return {monomial: value for monomial, value in result.items() if value}


def _quadratic(matrix):
    result = defaultdict(float)
    for a, b in product(range(3), repeat=2):
        result[tuple(int(i == a)+int(i == b) for i in range(3))] += matrix[a, b]
    return {monomial: value for monomial, value in result.items() if value}


def _linear(vector):
    return {tuple(int(i == axis) for i in range(3)):value
            for axis, value in enumerate(vector) if value}


def _molecular_operators(w, B, zeta, b1, b2, b3, f3, f4):
    # Explicit primitive sums as in the archived principal_reference.explicit.
    # c[i][j] is the coefficient of q_i p_j in the mixed term.
    n = len(w)
    modes = range(n)
    h2 = _quadratic(np.diag(B))
    r = [_quadratic(matrix) for matrix in b1]
    c = [[_linear(2*B*zeta[:, j, i]*np.sqrt(w[j]/w[i]))
          for j in modes] for i in modes]
    r2 = [[_quadratic(matrix) for matrix in row] for row in b2]
    a3 = []
    for i in modes:
        term = {}
        _add(term, _bracket(r[i], h2), 1/w[i])
        for j in modes:
            _add(term, _multiply(c[j][i], r[j]), -1/w[j])
        a3.append(term)

    pairs = [[_multiply(r[i], r[j]) for j in modes] for i in modes]
    a4 = []
    for i in modes:
        term = {}
        _add(term, _bracket(a3[i], h2), -1/w[i])
        for j in modes:
            _add(term, _multiply(r2[i][j], r[j]), -1/w[j])
            _add(term, _multiply(c[i][j], a3[j]), -1/w[j])
            for k in modes:
                _add(term, pairs[j][k], f3[i,j,k]/(2*w[j]*w[k]))
        a4.append(term)

    h4, h6, h8 = {}, {}, {}
    for i in modes:
        _add(h4, pairs[i][i], -0.5/w[i])
        _add(h6, _multiply(a3[i],a3[i]), -0.5/w[i])
        _add(h8, _multiply(a4[i],a4[i]), -0.5/w[i])
        for j in modes:
            _add(h6, _multiply(r2[i][j], pairs[i][j]), 0.5/(w[i]*w[j]))
            _add(h8, _multiply(_multiply(a3[i],r[j]), _bracket(r[i],r[j])),
                 1/(w[i]**2*w[j]))
            for k in modes:
                denom = w[i]*w[j]*w[k]
                triple = _multiply(r[i], pairs[j][k])
                _add(h6, triple, -f3[i,j,k]/(6*denom))
                _add(h8, _multiply(_quadratic(b3[i,j,k]), triple), -1/(6*denom))
                mixed = _linear(2*(b1[k] @ zeta[:,i,j])*np.sqrt(w[i]/w[j]))
                _add(h8, _multiply(a3[i], _multiply(mixed,pairs[j][k])), -1/denom)
                for l in modes:
                    if f4[i,j,k,l]:
                        _add(h8, _multiply(triple, r[l]), f4[i,j,k,l]/(24*denom*w[l]))
    return h2, h4, h6, h8


@lru_cache(maxsize=1)
def _rational_maps():
    # The archived expressions are rational scalar arithmetic in three
    # rotational constants and the input polynomial coefficients.
    specs = json.loads(files(__package__).joinpath("_principal_watson_maps.json").read_text())
    maps = {}
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub,
               ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Name,
               ast.Load, ast.Constant)
    for spec in specs:
        rows = tuple(tuple(x) for x in spec["rows"])
        generators = tuple(tuple(x) for x in spec["generators"])
        variables = {"A","B","C"} | {f"h{i}" for i in range(len(rows))}
        compiled = []
        for expression in spec["expressions"]:
            tree = ast.parse(expression, mode="eval")
            for node in ast.walk(tree):
                if (not isinstance(node, allowed)
                        or isinstance(node, ast.Name) and node.id not in variables):
                    raise ValueError("Invalid principal Watson map expression")
            compiled.append(compile(tree, "principal Watson map", "eval"))
        maps[spec["reduction"], spec["degree"]] = (rows, generators, tuple(compiled))
    return maps


def _reduce(degree, reduction, rotation, polynomial):
    rows, generators, compiled = _rational_maps()[reduction, degree]
    values = dict(zip(("A","B","C"), map(float, rotation), strict=True))
    values.update({f"h{i}":float(polynomial.get(powers,0)) for i,powers in enumerate(rows)})
    weights = tuple(eval(expression, {"__builtins__":{}}, values) for expression in compiled)
    return weights[:degree+1], dict(zip(generators, weights[degree+1:], strict=True))


def _contact(rotation, reduction, h2, h4, h6, h8):
    quartics, s3 = _reduce(4, reduction, rotation, h4)
    t = _bracket(s3,h2)
    u = _bracket(s3,t)
    v = _bracket(s3,h4)
    r4 = dict(h4)
    _add(r4,t)
    h6_reduced = dict(h6)
    _add(h6_reduced,u,0.5)
    _add(h6_reduced,v)
    sextics, s5 = _reduce(6, reduction, rotation, h6_reduced)
    h8_reduced = dict(h8)
    _add(h8_reduced,_bracket(s3,u),1/6)
    _add(h8_reduced,_bracket(s3,v),0.5)
    _add(h8_reduced,_bracket(s3,h6))
    _add(h8_reduced,_bracket(s5,r4))
    octics, _ = _reduce(8, reduction, rotation, h8_reduced)
    return quartics, sextics, octics
