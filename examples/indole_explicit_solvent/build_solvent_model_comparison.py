"""Write complete QM15 versus fixed-charge solvent-shift tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def build(qm15_path,mm_path,out):
    out.mkdir(exist_ok=True,parents=True)
    if not qm15_path.exists() or not mm_path.exists():return dict(status='PENDING',reason='Both complete ensemble averages are required')
    qm=json.loads(qm15_path.read_text());mm=json.loads(mm_path.read_text())
    if qm['status']!='PASS' or mm['status']!='PASS':return dict(status='PENDING')
    rows=[];increments=[]
    for label,result in [('QM15',qm),('all_MM',mm)]:
        mc=result['methods']['MC'];tda=result['methods']['TDA']
        assert mc['status']==tda['status']=='PASS'
        assert [x['id'] for x in mc['clusters']]==[x['id'] for x in tda['clusters']]
        for a,b in zip(mc['clusters'],tda['clusters'],strict=True):
            assert abs(a['population']-b['population'])<1e-12
            rows.append([label,a['id'],a['population'],a['Lb_shift_ev'],a['La_shift_ev'],b['Lb_shift_ev'],b['La_shift_ev']])
        rows.append([label,'MEAN',1.,mc['mean_shift_ev']['Lb'],mc['mean_shift_ev']['La'],tda['mean_shift_ev']['Lb'],tda['mean_shift_ev']['La']])
    for q,m in zip(rows[:7],rows[7:],strict=True):
        assert q[1]==m[1] and abs(q[2]-m[2])<1e-12
        increments.append(['QM15_minus_all_MM',q[1],q[2]]+[a-b for a,b in zip(q[3:],m[3:],strict=True)])
    header=['environment','cluster','population','MC_Lb_shift_eV','MC_La_shift_eV','TDA_PBE0_Lb_shift_eV','TDA_PBE0_La_shift_eV']
    for name,data in [('solvent_shifts.csv',rows),('quantum_shell_increment.csv',increments)]:
        with (out/name).open('w',newline='') as stream:
            writer=csv.writer(stream,lineterminator='\n');writer.writerow(header);writer.writerows(data)
    slash=chr(92)
    lines=[slash+'begin{table*}',slash+'centering',slash+'caption{Indole solvent shifts (eV) and population-weighted means. QM15 includes fifteen quantum waters; all MM represents all waters by fixed TIP3P-FB charges.}',slash+'begin{tabular}{llrrrrr}',slash+'hline','Model & Cluster & Population & MC $L_b$ & MC $L_a$ & TDA $L_b$ & TDA $L_a$ '+slash*2,slash+'hline']
    for row in rows:
        lines.append(' & '.join([row[0].replace('_',slash+'_'),row[1],f'{row[2]:.5f}']+[f'{v:.4f}' for v in row[3:]])+' '+slash*2)
    lines.extend([slash+'hline',slash+'end{tabular}',slash+'end{table*}'])
    (out/'solvent_shifts.tex').write_text('\n'.join(lines)+'\n')
    result=dict(status='PASS',unit='eV',sign_convention='solution minus vacuum; negative is a red shift',rows=[dict(zip(header,row)) for row in rows],quantum_shell_increment=[dict(zip(header,row)) for row in increments])
    (out/'solvent_shifts.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('qm15',type=Path);p.add_argument('all_mm',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    result=build(a.qm15,a.all_mm,a.output)
    print(json.dumps(dict(status=result['status'])),flush=True)


if __name__=='__main__':main()
