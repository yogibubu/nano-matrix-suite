"""Fit one global positive repulsive coefficient to synthetic shape constraints.

The protected set contains retained E/G geometries and the reconstructed contact
scans. Excluded electronic observations are not used to determine the basis or
coefficient. The radial support is part of the explicit fitting request.
"""
import argparse
from pathlib import Path
p=argparse.ArgumentParser()
for key in ('model','targets','output'):p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--shape-geometries',type=Path,nargs='+',required=True);p.add_argument('--host',required=True);p.add_argument('--inner-radius',type=float,required=True);p.add_argument('--outer-radius',type=float,required=True);p.add_argument('--envelope-power',type=int);p.add_argument('--curve-release-width',type=float);p.add_argument('--force-compatible-jets',type=Path);p.add_argument('--gap-power',type=int,default=2);p.add_argument('--flat-order',type=int,default=4);a=p.parse_args()
from matrix_architect.contact_field_protocol import complete_contact_extrapolation
complete_contact_extrapolation(a)
