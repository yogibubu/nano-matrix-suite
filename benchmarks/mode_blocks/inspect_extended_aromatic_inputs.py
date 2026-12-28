"""Read-only audit of archived inputs before extending aromatic cascades.

Run numerical inspection on the selected compute host. No electronic job or
force-field reconstruction from a line list is attempted.
"""
import argparse
import hashlib
import json
from math import comb
from pathlib import Path
import platform
import re

import numpy as np
from matrix_gaussian.fchk import read_gaussian_fchk, BOHR_TO_ANGSTROM


def product_counts(frequencies, cutoff, maximum_quanta=3):
    """Count screened q<=3 products without materializing occupation vectors."""
    if maximum_quanta != 3:
        raise ValueError('This inspection counts the declared q<=3 domain')
    w = np.sort(np.asarray(frequencies, dtype=float))
    if not len(w) or np.any(w <= 0) or not np.all(np.isfinite(w)):
        raise ValueError('A complete stable harmonic frequency list is required')
    counts = [1, int(np.sum(w <= cutoff)), 0, 0]
    for i in range(len(w)):
        counts[2] += max(0, int(np.searchsorted(w, cutoff-w[i], side='right'))-i)
        for j in range(i, len(w)):
            counts[3] += max(0, int(np.searchsorted(w, cutoff-w[i]-w[j], side='right'))-j)
    return counts


def inspect(path, cutoff):
    raw = path.read_bytes()
    text = raw.decode('utf-8', errors='replace')
    row = dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    if path.suffix.lower() == '.fchk':
        fields = [match.group(1).strip() for line in text.splitlines()
                  if (match := re.match(r'^(.+?)\s+[IRC](?:\s+N=\s*\d+|\s+[-+\d])', line))]
        row.update(kind='formatted checkpoint',
                   field_description=text.splitlines()[:2],
                   relevant_labels=[x for x in fields if any(t in x.lower() for t in
                                    ('anharm', 'cubic', 'quartic', 'dipole', 'derivative'))])
        try:
            data = read_gaussian_fchk(path)
        except ValueError as error:
            row['harmonic_adapter_error'] = str(error)
            return row
        atoms = data.atomic_numbers
        row.update(kind='formatted checkpoint', atoms=len(atoms), modes=3*len(atoms)-6,
                   atomic_number_counts={str(int(z)): int(np.sum(atoms == z)) for z in np.unique(atoms)},
                   field_description=text.splitlines()[:2],
                   hessian_values=len(data.cartesian_hessian_lower),
                   dipole_derivative_values=data.dipole_derivatives_au_per_bohr.size,
                   anharmonic_frequency_values=data.anharmonic_frequencies_cm.size,
                   relevant_labels=[x for x in fields if any(t in x.lower() for t in
                                    ('anharm', 'cubic', 'quartic', 'dipole', 'derivative'))])
        xyz = data.cartesian_coordinates_bohr*BOHR_TO_ANGSTROM
        centered = xyz-xyz.mean(axis=0)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        distances = centered@vh[-1]
        row['best_plane_rms_angstrom'] = float(np.sqrt(np.mean(distances**2)))
        w = data.harmonic_frequencies_cm
        row['harmonic_frequency_count'] = len(w)
        if len(w):
            row.update(minimum_frequency_cm=float(min(w)), maximum_frequency_cm=float(max(w)),
                       unstable_frequencies=int(np.sum(w <= 0)))
        if len(w) == row['modes'] and np.all(w > 0):
            counts = product_counts(w, cutoff)
            row.update(product_counts_by_quanta=counts, screened_q3_products=sum(counts),
                       unscreened_q3_products=comb(len(w)+3, 3),
                       carrier_modes_2800_3400_cm_one_based=(np.flatnonzero((w >= 2800) & (w <= 3400))+1).tolist())
    else:
        upper = text.upper()
        row.update(kind='text archive', cubic_table='CUBIC FORCE CONSTANTS IN NORMAL MODES' in upper,
                   quartic_table='QUARTIC FORCE CONSTANTS IN NORMAL MODES' in upper,
                   normal_terminations=upper.count('NORMAL TERMINATION'),
                   route_lines=[x.strip() for x in text.splitlines() if x.lstrip().startswith('#')])
        if path.suffix.lower() == '.dat':
            lines = [line.split() for line in text.splitlines() if line.strip()]
            row.update(numerical_rows=len(lines), column_counts=sorted({len(x) for x in lines}),
                       derivative_tensor_not_established=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cutoff-cm', type=float, default=3500.)
    args = parser.parse_args()
    result = dict(host=platform.node(), cutoff_cm=args.cutoff_cm,
                  files=[inspect(path, args.cutoff_cm) for path in args.input],
                  new_electronic_jobs=0, cascades_started=0,
                  scope='Archived-input inspection and harmonic product counts only. '
                        'Anharmonic spectra do not substitute for force/property tensors.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
