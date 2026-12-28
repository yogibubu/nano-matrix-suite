"""Lightweight covariance/additivity checks on every current molecular packet."""
import hashlib,json
from pathlib import Path
import numpy as np
import pbe_family_bridge as bridge
from reference_spectral_mc import RootReference,product_operator


def main():
 root=Path(__file__).resolve().parents[3];folder=root/'docs/research/mr_pbe/reference_spectral_benchmark';source=folder/'molecular_validation.json';r=json.loads(source.read_text());assert r['status']=='PASS'
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();rng=np.random.default_rng(20261224);fragments=[];covariance=[]
 for name,c in r['cases'].items():
  records=[r['state_records'][s['key'].removeprefix('molecular/')] for s in c['states']];n=len(records);parts=np.array([bridge.base_and_channels(p) for p in records]);projectors=np.array([np.diag(np.eye(n)[i]) for i in range(n)])
  f=RootReference(np.diag([p['energies_hartree']['CASSCF'] for p in records]),projectors,np.array([s['index'] for s in c['states']]),*(np.diag(parts[:,i]) for i in range(4)))
  h,d,coeff=f.operator(c['weights']);np.testing.assert_allclose(h,c['operator_hartree'],atol=1e-10,rtol=0);np.testing.assert_allclose(list(coeff.values()),list(c['coefficients'].values()),atol=1e-14,rtol=0)
  u=np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))[0];rot=f.in_basis(u).operator(c['weights'])[0];err=float(np.max(abs(rot-u.conj().T@h@u)));assert err<1e-10;covariance.append(err)
  single=product_operator([f]);assert np.max(abs(single['counterterm']))<1e-12;fragments.append((name,f))
 products=[]
 for name,f in fragments:
  for other,g in fragments:
   w=rng.random((len(f.indices),len(g.indices)));p=product_operator([f,g],w);err=float(np.max(abs(p['operator']-p['target'])));assert err<1e-10;products.append(dict(factors=[name,other],operator_error_hartree=err))
 out=dict(status='PASS',request=dict(driver_sha256=sha(__file__),source_sha256=sha(source),operator_owner_sha256=sha(Path(__file__).with_name('reference_spectral_mc.py')),bridge_owner_sha256=sha(bridge.__file__)),molecular_systems=len(fragments),physical_states=sum(len(f.indices) for _,f in fragments),max_covariance_error_hartree=max(covariance),products=products,max_product_error_hartree=max(p['operator_error_hartree'] for p in products))
 (folder/'operator_closure.json').write_text(json.dumps(out,indent=2)+'\n');print('MOLECULAR_OPERATOR_CLOSURE PASS',out['max_covariance_error_hartree'],out['max_product_error_hartree'])


if __name__=='__main__':main()
