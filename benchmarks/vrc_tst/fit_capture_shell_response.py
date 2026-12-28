"""Fit retained contact jets against the frozen outer-boundary interaction.

The smooth SMITH rigid-fragment pullback supplies angular response from the
preceding field at its supported radius. Only radial/angular residual jets are
fitted. No electronic point, symmetry calculation or excluded target is added.
"""
import argparse
from pathlib import Path
p=argparse.ArgumentParser()
for key in ('model','targets','jets','output'):p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--host',required=True);a=p.parse_args()
from matrix_architect.contact_field_protocol import reconstruct_contact_response
reconstruct_contact_response(a)
