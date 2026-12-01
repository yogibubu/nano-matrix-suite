"""Extract MP2/PCS2 Cl/S/O geometries from the NewVenusSpecies SI."""
from __future__ import annotations
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SI = Path('/example/local-workspace/Documents/git/manuscripts/NewVenusSpecies/SI_optimized_structures.tex')
OUT = ROOT / 'data' / 'lcb26' / 'venus_clso'

def main() -> None:
    text = SI.read_text(encoding='utf-8')
    records = []
    blocks = re.findall(r'\\begin\{verbatim\}\n(.*?)\\end\{verbatim\}', text, re.S)
    for block in blocks:
        lines = [x.strip() for x in block.splitlines() if x.strip()]
        if len(lines) < 3 or not lines[0].isdigit(): continue
        title = lines[1]
        level = 'L1' if 'MP2/' in title else ('L2' if 'PCS2' in title else None)
        if level is None: continue
        n = int(lines[0]); atoms = lines[2:2+n]
        if len(atoms) != n: continue
        parsed = []
        for line in atoms:
            fields = line.split()
            if len(fields) != 4: break
            parsed.append([fields[0], *[float(x) for x in fields[1:]]])
        if len(parsed) != n or not all(a[0] in {'Cl','S','O'} for a in parsed): continue
        name = re.sub(r'\\s+', '', title.split('  ')[0]).replace('PCS2','').replace('MP2/','')
        ident = re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_').lower()
        records.append({'identifier': ident + '_' + level.lower(), 'name': name, 'level': level, 'source': str(SI), 'source_title': title, 'atoms': parsed})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'records.json').write_text(json.dumps(records, indent=2, sort_keys=True)+'\n')
    pairs=[]
    by_name={r['name']:r for r in records}
    for name in sorted(by_name):
        if name.endswith('MP2'): continue
    groups={}
    for r in records: groups.setdefault(re.sub(r'\s+(MP2|PCS2).*','',r['name']), []).append(r)
    for name, vals in groups.items():
        l1=next((v for v in vals if v['level']=='L1'),None); l2=next((v for v in vals if v['level']=='L2'),None)
        if l1 and l2: pairs.append({'name':name,'l1_identifier':l1['identifier'],'l2_identifier':l2['identifier']})
    (OUT/'pairs.json').write_text(json.dumps(pairs, indent=2, sort_keys=True)+'\n')
    print(json.dumps({'records':len(records),'pairs':len(pairs),'output':str(OUT)}, sort_keys=True))
if __name__ == '__main__': main()
