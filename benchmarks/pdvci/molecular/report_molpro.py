"""Compare precise Molpro XML variables with the identical finite HO control."""
import hashlib
import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

HERE=Path(__file__).resolve().parent


def report():
    xml=HERE/'molpro_h2co_shared.xml'
    root=ET.parse(xml).getroot()
    def values(name, tree=root):
        found=[node for node in tree.iter() if node.tag.rsplit('}',1)[-1]=='variable'
               and node.get('name')==name]
        if len(found)!=1:
            raise ValueError(f'expected one precise {name} variable')
        return np.array([float(c.text) for c in found[0]])[::-1]
    frequency=values('VCI_FREQ'); intensity=values('VCI_INTENS')
    native=json.loads((HERE/'molpro_native_reference.json').read_text())['results'][-1]
    rows=[]
    for r,f,i in zip(native['fundamentals'],frequency,intensity):
        rows.append(dict(**r,molpro_cm=float(f),molpro_ir_km_mol=float(i),
            full_vci_frequency_difference_cm=float(r['full_vci_cm']-f),
            full_vci_ir_difference_km_mol=float(r['full_ir_km_mol']-i),
            pdvci_frequency_difference_cm=float(r['pdvci_cm']-f),
            pdvci_ir_difference_km_mol=float(r['pdvci_ir_km_mol']-i)))
    out=dict(program='Molpro 2025.3, conventional VCI version 2',
        source='XML VCI_FREQ and VCI_INTENS, not the rounded output table',
        units_note='VCI_INTENS XML unit attribute is CM-1; output column documents km/mol',
        xml_sha256=hashlib.sha256(xml.read_bytes()).hexdigest(),
        surface_sha256=hashlib.sha256((HERE/'h2co_shared.pot').read_bytes()).hexdigest(),
        method='Imported B3LYP/6-31G(d) quartic PES and cubic dipole',
        electronic_initialization='HF/STO-3G initializes Molpro dimensions only; replaced by external surface and modes',
        kinetic='VAM=0 in POLY, VSCF and VCI, identical diagonal kinetic energy in native control',
        space='HO functions, total quanta <=8, each occupation <=8, ground-state configuration reference',
        dimension=3003,selected=native['pdvci']['selected'],
        conventional_block_dimensions=dict(A1=1001,B2=896,B1=588,A2=518),
        max_full_vci_frequency_difference_cm=max(abs(r['full_vci_frequency_difference_cm']) for r in rows),
        max_full_vci_ir_difference_km_mol=max(abs(r['full_vci_ir_difference_km_mol']) for r in rows),
        max_full_vci_ir_relative_difference=max(abs(r['full_vci_ir_difference_km_mol']/r['molpro_ir_km_mol']) for r in rows),
        max_pdvci_frequency_difference_cm=max(abs(r['pdvci_frequency_difference_cm']) for r in rows),
        max_pdvci_ir_relative_difference=max(abs(r['pdvci_ir_difference_km_mol']/r['molpro_ir_km_mol']) for r in rows),
        results=rows)
    assert out['max_pdvci_frequency_difference_cm']<.1
    assert out['max_pdvci_ir_relative_difference']<.001
    selected_xml=HERE/'molpro_h2co_selected.xml'
    selected_tree=ET.parse(selected_xml).getroot()
    selected_f=values('VCI_FREQ',selected_tree)
    selected_i=values('VCI_INTENS',selected_tree)
    text=(HERE/'molpro_h2co_selected.out').read_text()
    configurations={}
    for match in re.finditer(r'^\s*(\d)\^1\s+\w+\s+[-.\d]+\s+[-.\d]+\s+[-.\d]+\s+[-.\d]+\s+\w\s+(\d+)\s+(\d+)',text,re.M):
        configurations[match[1]]=dict(selected=int(match[2]),candidate_block=int(match[3]))
    out['molpro_configuration_selected']=dict(
        spaces='independent state-specific selections; not a shared 12-root space',
        parameters='version=1, THRSEL=0.02, THRECORR=1 cm-1, THRUP=THRCF=1e-14',
        frequencies_cm=selected_f.tolist(),ir_km_mol=selected_i.tolist(),
        max_frequency_difference_from_molpro_full_cm=float(max(abs(selected_f-frequency))),
        max_ir_relative_difference_from_molpro_full=float(max(abs(selected_i-intensity)/intensity)),
        configurations=configurations,xml_sha256=hashlib.sha256(selected_xml.read_bytes()).hexdigest())
    (HERE/'molpro_comparison.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='results'},indent=2))


if __name__=='__main__':
    report()
