"""Count explicit native PES products by distinct primitive identifiers.

This audit does not infer primitive support from modal tensor indices and
never promotes a local derivative model into a qualified physical PES.
Frozen-parent and finite-amplitude completion terms need their own audit.
"""
from collections import Counter
import math
from numbers import Integral


def summarize_native_support(terms):
    """Describe a canonical list of native monomials without numerical pruning.

    Each record supplies ``indices`` and ``coefficient_cm``. Repeated indices
    denote powers; different index orderings denote the same product and are
    rejected as duplicates. Exactly zero coefficients are counted separately.
    """
    products = Counter()
    nonzero = Counter()
    groups = {n: set() for n in range(1, 5)}
    seen = set()
    for term in terms:
        indices = tuple(term['indices'])
        if (not 2 <= len(indices) <= 4 or any(
                isinstance(i, bool) or not isinstance(i, Integral) or i < 0
                for i in indices)):
            raise ValueError('Expected two to four nonnegative primitive identifiers')
        canonical = tuple(sorted(indices))
        if canonical in seen:
            raise ValueError('Repeated canonical native product')
        seen.add(canonical)
        coefficient = float(term['coefficient_cm'])
        if not math.isfinite(coefficient):
            raise ValueError('Finite native coefficient required')
        support = frozenset(indices)
        n = len(support)
        products[n] += 1
        if coefficient != 0:
            nonzero[n] += 1
            groups[n].add(support)
    maximum = max(nonzero, default=0)
    return dict(
        schema='matrix.architect.native_support.v1',
        classification='distinct internal primitive identifiers per explicit product',
        sectors={str(n): dict(products=products[n], nonzero_products=nonzero[n],
                              nonzero_primitive_groups=len(groups[n]))
                 for n in range(1, 5)},
        total_products=sum(products.values()),
        maximum_explicit_primitive_support=maximum,
        explicit_support_within_zaff3=maximum <= 3,
        explicit_support_within_zaff4=maximum <= 4,
        frozen_parent_audited=False, finite_amplitude_completion_audited=False,
        physical_field_qualification_inferred=False,
    )


def main():
    import argparse
    import hashlib
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source = Path(args.input)
    data = source.read_bytes()
    record = json.loads(data)
    result = summarize_native_support(record['terms'])
    result.update(source=str(source), source_sha256=hashlib.sha256(data).hexdigest(),
                  declared_model_level=record.get('model_level'),
                  source_physical_field_qualified=record.get('physical_field_qualified', False))
    target = Path(args.output)
    if target.exists():
        if json.loads(target.read_text()) != result:
            raise ValueError('An existing audit cannot be overwritten with different inputs')
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
