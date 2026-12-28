"""Lightweight report assembly from completed remote verification records."""
import csv
import hashlib
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[3]
    out=root/'docs/research/mr_pbe/reference_spectral_mc'
    record=json.loads((out/'validation.json').read_text())
    native=json.loads((out/'native_bridge_replay.json').read_text())
    assert record['status']==native['status']=='PASS'
    source=root/'examples/indole_mcpdft/mr_benchmarks'
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for name,key in [('reference_spectral_mc.py','owner_sha256'),('verify_reference_spectral_mc.py','driver_sha256'),('pbe_family_bridge.py','bridge_owner_sha256')]:
        assert digest(source/name)==record['request'][key]
    assert digest(out/'native_bridge_replay.json')==record['request']['native_replay_sha256']
    assert digest(source/'audit_pbe_family_bridge.py')==native['request']['driver_sha256']
    result=record['indole'];c=result['coefficients']
    with (out/'indole.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['state','energy_hartree','excitation_ev','pure_root_I_ND','common_CAS_antiparallel'])
        for i,name in enumerate(['S0','Lb','La']):
            gap=0 if i==0 else result[name+'_ev']
            writer.writerow([name,result['eigenvalues_hartree'][i],gap,result['physical_root_indices'][i],c['CAS_antiparallel']])
    lines=[r'\begin{center}',r'\begin{tabular}{lrr}',r'\toprule State & Energy / hartree & Excitation / eV\\',r'\midrule']
    for i,name in enumerate(['S0','Lb','La']):
        gap=0 if i==0 else result[name+'_ev']
        label={'S0':r'$S_0$','Lb':r'$L_b$','La':r'$L_a$'}[name]
        lines.append(f'{label} & {result["eigenvalues_hartree"][i]:.10f} & {gap:.6f}'+r'\\')
    lines += [r'\bottomrule\end{tabular}\end{center}',
              f'The $L_a-L_b$ separation is {result["La_minus_Lb_ev"]:.6f} eV. '
              'The independent native grid evaluation reproduces the energies within '
              f'{result["native_energy_replay_error_hartree"]:.2g} hartree.',
              r'\begin{center}\small\begin{tabular}{lrr}',
              r'\toprule Product reference & Raw error / hartree & Corrected error / hartree\\\midrule']
    for case in record['products']:
        lines.append(f'{case["case"]} & {case["raw_error_hartree"]:.6f} & {case["operator_error_hartree"]:.2g}'+r'\\')
    lines += [r'\bottomrule\end{tabular}\end{center}',
              'The errors are maximum matrix-element differences from the exact tensor sum. '
              'Tests also cover complex unitary changes of representation, non-product joint weights '
              'with induced marginals, noncommuting Hermitian response matrices, zero responses, '
              'and the single-factor identity. These are product-limit operator tests, not '
              'electronic calculations on interacting complexes. All numerical work ran on verified '
              'Mac Studio (Mac15,14), reusing the completed molecular reference.']
    (out/'results.tex').write_text('\n'.join(lines)+'\n')
    definition=dict(model='Reference-Hamiltonian spectral post-CASSCF MC-PBE',scale=.67,power=6,
                    reference={'roots':['S0','Lb','La'],'weights':[1/3]*3,'root_projectors':'Physical reference data transported covariantly; product projectors at independence'},
                    law='chi=min(1,(sum_s w_s I_ND_s / 0.67)^6); b=0.20+0.10*chi',
                    raw_operator='A+b*Kos-0.20*chi*Css-b*chi*Cos',
                    correction='Sum_X[(b_X-b_inf)Kos_X-0.20(chi_X-chi_inf)Css_X-(b_X*chi_X-b_inf*chi_inf)Cos_X]',
                    variational_problem='Rayleigh-Ritz for one fixed reference operator; reference coefficients are not varied with trial-state weights',
                    parameter_fitting=False,scope='Reference-partition additive completion, not a universal ensemble-density functional or a new off-diagonal state-mixing calculation')
    (out/'model_definition.json').write_text(json.dumps(definition,indent=2)+'\n')
    paths=[source/name for name in ['reference_spectral_mc.py','verify_reference_spectral_mc.py','pbe_family_bridge.py','audit_pbe_family_bridge.py']]
    paths += [out/name for name in ['validation.json','native_bridge_replay.json','indole.csv','model_definition.json','formulation.tex','results.tex']]
    if (out/'formulation.pdf').exists():paths.append(out/'formulation.pdf')
    manifest={str(path.relative_to(root)):digest(path) for path in paths}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Executed source identities, result identities and report tables: PASS')


if __name__=='__main__':main()
