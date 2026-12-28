#!/usr/bin/env python3
"""Project completed native GDV A2 responses into the frozen H20 normal basis."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import time
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign',type=Path);p.add_argument('--overlay',type=Path,required=True)
    p.add_argument('--wait-for-native',action='store_true')
    a=p.parse_args();r=a.campaign
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Use the verified remote compute host')
    import matrix_gaussian,matrix_trinity
    matrix_gaussian.__path__.insert(0,str(a.overlay/'matrix_gaussian'))
    matrix_trinity.__path__.insert(0,str(a.overlay/'matrix_trinity'))
    from matrix_gaussian.casscf_nac import read_gdv_casscf_energy_weighted_nac
    from matrix_gaussian.fchk import _read_fchk_blocks
    from matrix_trinity.vibronic_gaussian import align_gaussian_vibronic_data
    from matrix_trinity.reference_nac_lvc import reference_nac_lvc
    from matrix_gf.harmonic import CM_PER_HARTREE
    q=json.loads((r/'reference_qualification.json').read_text())
    if q['status']!='SPIN_AND_CI_SYMMETRY_VERIFIED':raise ValueError('Qualified electronic-state identities required')
    preparation=json.loads((r/'reference_matched/preparation.json').read_text())
    permutation=np.array(preparation['source_to_target_atom_index_zero_based'])
    inverse=np.argsort(permutation)
    with np.load(r/'fields/pyridine_three_state_tuning.npz')as saved:
        fields={k:saved[k]for k in saved.files}
    labels=list(fields['labels']);mapping=fields['dimensionless_coordinate_map_bohr']
    identity=hashlib.sha256(mapping.astype('<f8').tobytes()).hexdigest()
    masses=fields['masses_amu'];coordinates=fields['coordinates_bohr'];n=len(masses)
    numbers=np.array([7]+[6]*5+[1]*5)
    reference=dict(atomic_numbers=numbers,masses_amu=masses,coordinates_bohr=coordinates)
    _,_,v=np.linalg.svd(coordinates-np.average(coordinates,axis=0,weights=masses))
    normal=v[-1]
    weighted=mapping.reshape(n,3,27)*np.sqrt(masses)[:,None,None]
    oop=np.sum(np.einsum('axk,x->ak',weighted,normal)**2,axis=0)/np.sum(weighted**2,axis=(0,1))
    states=q['states'];e0=states['1']['MC_energy_hartree'];root=q['root_by_irrep']
    if a.wait_for_native:
        status=r/'projection_status.json'
        status.write_text(json.dumps(dict(status='WAITING_FOR_NATIVE_A2_RESPONSES'))+'\n')
        while True:
            texts=[(r/f'nac_{root[s]}_{root["A2"]}/job.log').read_text()for s in ['B1','B2']]
            if any('Error termination'in t for t in texts):
                status.write_text(json.dumps(dict(status='NATIVE_RESPONSE_REQUIRES_INSPECTION'))+'\n')
                raise RuntimeError('Preserve the stopped response; no automatic electronic restart')
            if all('Normal termination of Gaussian DV'in t for t in texts):break
            time.sleep(15)
        status.write_text(json.dumps(dict(status='PROJECTING_COMPLETED_NATIVE_RESPONSES'))+'\n')
    energies=np.array([states[str(root[s])]['MC_energy_hartree']-e0 for s in labels])
    g=np.zeros((27,3,3))
    for i in range(3):g[:,i,i]=fields['diagonal_gradients_hartree'][:,i]
    report={};rows=[]
    for other in ['B1','B2']:
        i=root[other];j=root['A2'];folder=r/f'nac_{i}_{j}'
        native=read_gdv_casscf_energy_weighted_nac(folder/'job.log',atom_count=n,
            native_iop10=100005+1000*i,selected_state=j)
        fchk=folder/'NAC.fchk'
        if not fchk.exists():
            subprocess.run(['/home/enzo/gaussian_versions/gdv.j32/gdv/formchk',
                str(folder/'NAC.chk'),str(fchk)],check=True,capture_output=True,text=True)
        b=_read_fchk_blocks(fchk)
        h=native['energy_weighted_cartesian_hartree_per_bohr']
        # K=1 stores this same energy-weighted vector as the Force job's
        # Cartesian gradient, allowing an independent frame/unit check.
        checkpoint_gradient=np.array(b['Cartesian Gradient']).reshape(n,3)
        residuals=[float(np.max(abs(checkpoint_gradient-sign*h)))for sign in [1,-1]]
        if min(residuals)>1e-8:raise ValueError('The checkpoint and printed coupling frames/units disagree')
        nmass=np.array(b['Real atomic weights'])[:n][inverse]
        packet=dict(atomic_numbers=np.array(b['Atomic numbers'],int)[inverse],masses_amu=nmass,
            coordinates_bohr=np.array(b['Current cartesian coordinates']).reshape(n,3)[inverse],
            gradient_hartree_per_bohr=h[inverse].ravel(),hessian_hartree_per_bohr2=np.zeros((3*n,3*n)),
            electronic=None)
        aligned=align_gaussian_vibronic_data(packet,reference)
        np.testing.assert_allclose(aligned['coordinates_bohr'],coordinates,atol=1e-7,rtol=0)
        cas_gap=states[str(j)]['CAS_energy_hartree']-states[str(i)]['CAS_energy_hartree']
        mc_gap=states[str(j)]['MC_energy_hartree']-states[str(i)]['MC_energy_hartree']
        result=reference_nac_lvc(aligned['gradient_hartree_per_bohr'].reshape(n,3),cas_gap,mc_gap,
            mapping,electronic_state_labels=[other,'A2'],coordinate_basis_id=identity,
            source_convention='bra_i_dH_CAS_ket_j_Eh_per_bohr')
        coupling=result['linear_vibronic_couplings_hartree']
        forbidden=oop if other=='B1'else 1-oop
        norm=float(coupling@coupling)
        if norm==0:raise ValueError('A zero native coupling requires independent inspection')
        forbidden_fraction=float(coupling@(forbidden*coupling)/norm)
        if forbidden_fraction>1e-8:raise ValueError('The projected response violates molecular-plane symmetry')
        first=labels.index(other);second=labels.index('A2')
        g[:,first,second]=g[:,second,first]=coupling
        report[other+'-A2']=dict(source_sha256=native['source_sha256'],CAS_gap_hartree=cas_gap,
            MC_gap_hartree=mc_gap,checkpoint_printed_vector_min_residual=min(residuals),
            checkpoint_gradient_relative_sign=[1,-1][int(np.argmin(residuals))],
            alignment_rmsd_bohr=aligned['alignment']['mass_weighted_rmsd_bohr'],
            forbidden_plane_parity_norm_fraction=forbidden_fraction,
            LVC_norm_cm=float(np.linalg.norm(coupling)*CM_PER_HARTREE))
        for k,value in enumerate(coupling):
            rows.append(dict(pair=other+'-A2',mode=k+1,frequency_cm=float(fields['frequencies_cm'][k]),
                lambda_cm_per_dimensionless_q=float(value*CM_PER_HARTREE),out_of_plane_fraction=float(oop[k])))
    optical=fields['FC_transition_dipoles_H20_au'];gram=optical@optical.T
    phase_error=float(np.max(abs(gram-np.diag(np.diag(gram)))))
    if phase_error>1e-12:raise ValueError('The isotropic FC control needs joint optical/state phase information')
    out=r/'projected_A2';out.mkdir(exist_ok=True)
    if (out/'pyridine_A2_LVC.npz').exists():raise RuntimeError('Preserve the completed coupling field')
    np.savez_compressed(out/'pyridine_A2_LVC.npz',labels=fields['labels'],
        electronic_origin_cm=np.diag(energies)*CM_PER_HARTREE,linear_couplings_cm=g*CM_PER_HARTREE,
        frequencies_cm=fields['frequencies_cm'],initial_gradient_cm=fields['initial_gradient_hartree']*CM_PER_HARTREE,
        transition_dipoles_H20_au=optical,coordinate_basis_id=identity)
    with (out/'normal_couplings.csv').open('w',newline='')as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (out/'qualification.json').write_text(json.dumps(dict(status='NATIVE_A2_LVC_PROJECTED',pairs=report,
        coordinate_basis_id=identity,optical_Gram_offdiagonal_maximum_au2=phase_error,
        global_pair_phase_scope='isotropic FC, dark A2 and orthogonal B1/B2 transition dipoles; no B1-B2 edge',
        direct_B1_B2_coupling_included=False,spectrum_convergence_certified=False),indent=2)+'\n')
    (r/'projection_status.json').write_text(json.dumps(dict(status='NATIVE_A2_LVC_PROJECTED',
        spectrum_convergence_certified=False))+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
