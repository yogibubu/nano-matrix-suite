"""Fit and independently certify all molecular stationary ZAFF3 fields."""
from pathlib import Path
import argparse
import socket

from refit_stationary_zaff_hierarchy import configure, fit_one
from validate_stationary_zaff_hierarchy import validate_one


if __name__ == '__main__':
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('verified Oracle host required')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('job', 'data', 'shared-code'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    configure(args.job, args.data, args.shared_code)
    for case, roles in (('H_NH3', ('reactant', 'TS', 'NH2', 'H2')),
                        ('OH_CH4', ('reactant', 'TS', 'OH', 'CH3', 'H2O'))):
        for role in roles:
            fit_one(args.job, args.data, case, role)
            result = validate_one(args.job, args.data, case, role)
            if result['highest_certified_level'] != 'ZAFF3':
                raise ValueError('stationary qualification failed: '+case+'/'+role)
    print('ALL_NINE_STATIONARY_FIELDS_CERTIFIED', flush=True)
