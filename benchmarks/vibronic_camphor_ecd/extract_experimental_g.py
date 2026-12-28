"""Recover the experimental camphor g trace from the published vector figure.

Only the burgundy g-exp trace is extracted; the gray ABS/ECD traces in this
figure are theoretical and MUST NOT be labelled experimental.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import pymupdf


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pdf',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    page=pymupdf.open(a.pdf)[0]
    candidates=[d for d in page.get_drawings() if d['color'] is not None
        and max(abs(x-y) for x,y in zip(d['color'],(136/255,34/255,85/255)))<1e-5
        and len(d['items'])>100]
    if len(candidates)!=1:raise RuntimeError('Unique experimental burgundy vector trace required')
    trace=candidates[0]
    # Axis/grid anchors in the source PDF: 225 and 250 nm; g=0 and g=0.1.
    # These are the actual tick-line coordinates, not text bounding boxes.
    x225,x250=49.46168518066406,80.19793701171875
    y0,y01=127.00955200195312,10.081558227539062
    points=[]
    for item in trace['items']:
        if item[0]!='l':raise RuntimeError('Unexpected non-linear vector primitive')
        points.extend([(float(v.x),float(v.y)) for v in item[1:]])
    points=sorted(set(points))
    rows=[(225+25*(x-x225)/(x250-x225),.1*(y0-y)/(y0-y01)) for x,y in points]
    bars=a.pdf.with_name('anisotropy-fig1.tikz')
    section=bars.read_text().split('%%%%%%%%%% CAMPHOR')[1].split('%%%%%%%%%% 3MCP')[0]
    experimental_bars=re.findall(r'\\addplot \[fill=clr8, draw=clr8\]\s*coordinates \{([^}]+)\};',section)
    values={int(k):float(v) for text in experimental_bars for k,v in re.findall(r'\((\d),([0-9.]+)\)',text)}
    if set(values)!={1,2,3}:raise RuntimeError('Experimental camphor R, D and g bars are incomplete')
    with (a.output/'experimental-g.csv').open('w') as stream:
        w=csv.writer(stream);w.writerow(['wavelength_nm','g_published_opposite_enantiomer'])
        w.writerows(rows)
    metadata=dict(schema='camphor.experimental.vector-extraction.v1',
        primary_experiment_doi='10.1016/S0301-0104(97)00258-9',
        republication_doi='10.1002/cphc.202400898',
        source_archive_member='camphor_lorentz0.08eV.pdf',
        source_archive_url='https://arxiv.org/src/2405.12893v1',
        source_pdf_sha256=hashlib.sha256(a.pdf.read_bytes()).hexdigest(),
        band_values_source_sha256=hashlib.sha256(bars.read_bytes()).hexdigest(),
        figure='Figure 6, burgundy g-exp(a) curve ONLY',
        source_enantiomer='opposite to the calculated (1S,4S); the source caption explicitly reverses calculated CD/g to match experiment',
        points=len(rows),wavelength_nm=[min(r[0] for r in rows),max(r[0] for r in rows)],
        calibration=dict(x225=x225,x250=x250,y0=y0,y01=y01),
        precision_note='Coordinates recovered from published line segments; no measurement error bars or raw experimental precision inferred',
        band_observations=dict(source='Numerical coordinates in anisotropy-fig1.tikz, camphor exp(a) bars; experimental Pulm et al. values re-expressed by Kerber et al.',
            D_atomic=values[2]/1000,R_in_e2_a0_hbar_over_me=values[1]/1000,
            g_electric_dipole_denominator=values[3]),
        theoretical_curves_excluded=True)
    (a.output/'experimental-source.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
