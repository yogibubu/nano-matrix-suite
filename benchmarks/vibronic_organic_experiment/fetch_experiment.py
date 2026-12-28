"""Archive primary experimental arrays from PhotochemCAD compound pages."""
from pathlib import Path
import argparse,hashlib,json,re,urllib.request

p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);source=a.output/'source';source.mkdir(exist_ok=True)
manifest={}
for name,path in [('anthracene','polycyclic-aromatic-hydrocarbons/anthracene'),('p-terphenyl','oligophenylenes/p-terphenyl')]:
    url='https://www.photochemcad.com/databases/common-compounds/'+path
    html=source/(name+'.html')
    if not html.exists():html.write_bytes(urllib.request.urlopen(url,timeout=30).read())
    text=html.read_text()
    for kind in ['absorption','emission']:
        match=re.search(r'let '+kind+r'Data\s*=\s*(\[.*?\]);',text,re.S)
        if match is None:raise ValueError(f'Experimental {kind} array not found: {url}')
        data=json.loads(match[1])
        (a.output/(name+'-'+kind+'-experiment.json')).write_text(json.dumps(dict(wavelength_nm=[r[0] for r in data],value=[r[1] for r in data],quantity='molar extinction coefficient' if kind=='absorption' else 'relative photon intensity per wavelength'),indent=2)+'\n')
    manifest[name]=dict(source_sha256=hashlib.sha256(html.read_bytes()).hexdigest(),url=url,solvent='cyclohexane',acquisition='tabulated arrays embedded in the primary database page, without image digitization')
(a.output/'sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
