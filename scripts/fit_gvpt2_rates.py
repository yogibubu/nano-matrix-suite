#!/usr/bin/env python3
"""Fit a saved common GVPT2 energy/rate table; never launches QC calculations."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(p) for p in sorted((ROOT/"packages").glob("*/src"))]
from matrix_trinity import GVPT2RateReference, fit_gvpt2_rate_model, fit_selected_gvpt2_rate_model, fit_conditional_quantum_rates, fit_transitionwise_quantum_rates, fit_hybrid_quantum_rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--controls", type=Path, help="JSON object of explicit fit controls")
    parser.add_argument("--report", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--select-model", action="store_true",
                        help="select stability/regularization using calibration-only state folds")
    mode.add_argument("--conditional-rates", action="store_true",
                      help="fit mode-relevance rate kernels conditional on a stable common energy model")
    mode.add_argument("--transitionwise", action="store_true",
                      help="select the positive response per family using internal state folds")
    mode.add_argument("--hybrid", action="store_true",
                      help="exact supplied rates through two total quanta, polynomial/kernel above; configurable through controls")
    args = parser.parse_args()
    reference = GVPT2RateReference.load(args.reference)
    controls = {} if args.controls is None else json.loads(args.controls.read_text())
    if not isinstance(controls, dict):
        parser.error("controls must be a JSON object")
    fit = (fit_hybrid_quantum_rates if args.hybrid else
           fit_transitionwise_quantum_rates if args.transitionwise else
           fit_conditional_quantum_rates if args.conditional_rates else
           fit_selected_gvpt2_rate_model if args.select_model else fit_gvpt2_rate_model)
    model = fit(reference, **controls)
    model.save(args.model)
    if args.report is not None:
        args.report.write_text(json.dumps(model.diagnostics, indent=2, allow_nan=False)+"\n")
    print(json.dumps(model.diagnostics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
