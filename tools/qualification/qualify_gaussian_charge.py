"""Numerical qualification of the normalized Gaussian radial interaction."""
from pathlib import Path
import argparse
import importlib.util
import json

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[2] / "packages/matrix-gfn2/src/matrix_gfn2/gaussian_charge.py"
    spec = importlib.util.spec_from_file_location("qualified_gaussian_charge", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kernel = module.gaussian_charge_coulomb
    rows = []
    for left, right in ((0.5, 0.0), (4.0, 1.0), (0.7, 2.0)):
        width = np.hypot(left, right)
        for factor in (0.0, 1e-8, 0.002, 0.01, 0.1, 0.5, 1.0, 3.0, 10.0, 100.0):
            r = factor * width
            v, d, d2 = kernel(r, left, right)
            for step in (1e-4, 5e-5, 2.5e-5):
                h = step * width
                plus = kernel(abs(r + h), left, right)
                minus = kernel(abs(r - h), left, right)
                fd1 = (plus[0] - minus[0]) / (2*h)
                fd2 = (np.sign(r+h)*plus[1] - np.sign(r-h)*minus[1]) / (2*h)
                rows.append(dict(width_left=left, width_right=right, distance=float(r), step=float(h),
                                 first_error=float(abs(fd1-d)), second_error=float(abs(fd2-d2))))
            assert np.allclose(kernel(r, right, left), (v, d, d2), atol=0, rtol=0)
        assert np.allclose(kernel(0, left, right),
                           (2/(np.sqrt(np.pi)*width), 0, -4/(3*np.sqrt(np.pi)*width**3)))
        far = 100 * width
        assert np.allclose(kernel(far, left, right), (1/far, -1/far**2, 2/far**3), rtol=1e-14, atol=0)
    x = np.linspace(0, 8, 10001)
    density = 4/np.sqrt(np.pi) * x*x*np.exp(-x*x)
    normalization = float(np.sum((density[:-1]+density[1:])*np.diff(x)/2))
    assert abs(normalization-1) < 1e-12
    # Broadcasting and invalid-input contracts.
    assert kernel(np.zeros((2, 1)), np.array([1., 2., 3.]))[0].shape == (2, 3)
    invalid = 0
    for values in ((1, 0, 0), (-1, 1, 0), (1, -1, 0), (np.nan, 1, 0), (1, np.inf, 0)):
        try:
            kernel(*values)
        except ValueError:
            invalid += 1
        else:
            raise AssertionError("invalid Gaussian input was accepted")
    maximum_first = max(r["first_error"] for r in rows)
    maximum_second = max(r["second_error"] for r in rows)
    assert maximum_first < 1e-7 and maximum_second < 1e-7
    result = dict(scope="Radial Gaussian value and derivatives only; no molecular gradient or Hessian qualification",
                  checks=len(rows), normalization=normalization, invalid_inputs_rejected=invalid,
                  maximum_first_error=maximum_first, maximum_second_error=maximum_second, rows=rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
