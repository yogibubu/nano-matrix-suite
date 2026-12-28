"""Reduce a computed sigma response to one shared, selective hole operator.

Only internal relaxation work and reference occupations determine eta;
no target energy is read. Matrix covariance and common-offset checks are
independent of the native electronic response acquisition.
"""
import hashlib,json
from pathlib import Path
import numpy as np
EV=27.211386245988


def main():
 root=Path(__file__).resolve().parents[3];base=root/'docs/research/mr_pbe';response=base/'pyridine_sigma_relaxation/result.json';diagnostic=base/'reference_spectral_benchmark/pyridine_number_operator.json'
 load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 r=load(response);d=load(diagnostic);assert r['status']==d['status']=='PASS';assert not r['request']['uses_target_energies']
 p=d;q=np.array(p['projected_number_operator']);occ=np.diag(q);h=np.array(p['baseline_operator_hartree'])
 np.testing.assert_allclose(np.diag(h),r['baseline_energies_hartree'],atol=1e-10,rtol=0)
 k=r['n_hole_lowering_ev'];eta=k/(occ[0]-occ[1]);correction=eta/EV*(q-occ[0]*np.eye(3));corrected=h+correction
 e=np.linalg.eigvalsh(corrected);exc=(e[1:]-e[0])*EV;np.testing.assert_allclose(exc[0],r['relaxed_excitation_ev'][0],atol=1e-9,rtol=0)
 # Independently evaluate excitation differences directly from occupation work.
 direct=np.array(r['baseline_excitation_ev'])+eta*(occ[1:]-occ[0]);np.testing.assert_allclose(exc,direct,atol=1e-9,rtol=0)
 rng=np.random.default_rng(20261224);u=np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))[0]
 covariance=float(np.max(abs(np.linalg.eigvalsh(u.conj().T@corrected@u)-e)));assert covariance<1e-10
 shifted=np.linalg.eigvalsh(corrected+.123*np.eye(3));np.testing.assert_allclose(shifted[1:]-shifted[0],e[1:]-e[0],atol=1e-10,rtol=0)
 out=dict(status='PASS',request=dict(driver_sha256=sha(Path(__file__)),response_sha256=sha(response),NTO_diagnostic_sha256=sha(diagnostic),uses_target_energies=False,scale=.67,power=6),
   eta_ev=float(eta),n_hole_work_ev=k,occupations=occ.tolist(),number_operator=q.tolist(),correction_operator_hartree=correction.tolist(),corrected_operator_hartree=corrected.tolist(),
   corrected_excitation_ev=exc.tolist(),separation_ev=float(exc[1]-exc[0]),pi_spectator_change_ev=float(exc[1]-r['baseline_excitation_ev'][1]),
   covariance_error_hartree=covariance,
   scope='One common projected n-number operator; eta follows computed n-hole relaxation work. Pure-pi active spaces have no active sigma-hole contribution.')
 dest=base/'reference_spectral_benchmark/pyridine_hole_response.json';dest.write_text(json.dumps(out,indent=2)+'\n');print('PHYSICAL_HOLE_RESPONSE PASS',eta,exc)


if __name__=='__main__':main()
