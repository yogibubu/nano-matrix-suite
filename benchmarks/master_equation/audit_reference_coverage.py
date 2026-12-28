"""Inventory every declared input keyword in the pinned MESS/TUMME sources.

A source inventory is deliberately separate from a scientific capability
qualification. Unreviewed declarations cannot count toward functional parity.
"""
from pathlib import Path
import hashlib
import json
import re
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':
        raise SystemExit('verified Mac Studio required')
    root=Path(__file__).resolve().parents[2];reference=root/'reference'
    mess=reference/'MESS';tumme=reference/'TUMME2023'
    entries=[];hashes={}
    for path in sorted((mess/'src').rglob('*.cc')):
        relative='MESS/'+str(path.relative_to(mess));hashes[relative]=digest(path)
        group=''
        for number,line in enumerate(path.read_text(errors='replace').splitlines(),1):
            if line.lstrip().startswith('//'):
                continue
            found=re.search(r'\bKeyGroup\s+(\w+)',line)
            if found:
                group=found.group(1)
            for match in re.finditer(r'\bKey\s+\w+\s*\(\s*"([^"]+)"',line):
                entries.append(dict(reference='MESS',file=relative,line=number,group=group,
                                    keyword=match.group(1).strip(),review_status='unreviewed'))
    path=tumme/'src/global_lib.py';relative='TUMME2023/src/global_lib.py';hashes[relative]=digest(path)
    group=''
    for number,line in enumerate(path.read_text().splitlines(),1):
        found=re.search(r'^class\s+(\w+)',line)
        if found:
            group=found.group(1)
        if group=='Key_class':
            for match in re.finditer(r'^\s+__\w+\s*=\s*[\'"]([^\'"]+)',line):
                entries.append(dict(reference='TUMME2023',file=relative,line=number,group=group,
                                    keyword=match.group(1),review_status='unreviewed'))
    report=dict(schema='matrix.kinetics.reference_keyword_inventory.v1',
        mess_revision=subprocess.check_output(['git','-C',str(mess),'rev-parse','HEAD'],text=True).strip(),
        tumme_release_doi='10.5281/zenodo.7943284',source_sha256=hashes,entries=entries,
        counts={name:sum(e['reference']==name for e in entries) for name in ('MESS','TUMME2023')},
        functional_parity_certified=False,
        scope='Complete syntactic census for the named source declarations, including optional compiled features. Each declaration needs semantic review, owner mapping and a passing acceptance case before full functional parity can be certified.')
    output=root/'qualification/reference_keyword_inventory.json'
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(counts=report['counts'],output=str(output)),indent=2))


if __name__=='__main__':
    main()
