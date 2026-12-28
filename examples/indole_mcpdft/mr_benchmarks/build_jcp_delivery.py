"""Package only the adopted PBE-family article and supporting equations."""
import hashlib,json,zipfile
from pathlib import Path


def main():
 root=Path(__file__).resolve().parents[3];report=root/'docs/research/mr_pbe/reference_spectral_benchmark'
 data=json.loads((report/'manifest.json').read_text());paths=set(data)
 paths.discard('docs/research/mr_pbe/reference_spectral_benchmark/manifest.json')
 scripts=['pbe_family_bridge.py','reference_spectral_mc.py','ensemble_mc_size_consistency.py','natural_static_measure.py','complete_physical_hole_response.py','verify_molecular_operator_closure.py','verify_pyridine_cas87.py','build_jcp_delivery.py']
 paths.update('examples/indole_mcpdft/mr_benchmarks/'+n for n in scripts)
 paths.update(['docs/research/mr_pbe/reference_spectral_benchmark/README.md','docs/research/mr_pbe/pyridine_sigma_relaxation/result.json','docs/research/mr_pbe/pyridine_sigma_relaxation/verification.json','examples/indole_mcpdft/basis/jun-cc-pvtz.gbs','examples/indole_mcpdft/indole_published.xyz','examples/indole_mcpdft/mr_benchmarks/geometries/pyridine.xyz','packages/matrix-qm/src/matrix_qm/basis_sets/3F12red.gbs'])
 for p in (root/'examples/indole_mcpdft/monodeterminant_pilot/basis_extension').glob('*'):
  if p.is_file():paths.add(str(p.relative_to(root)))
 for p in (root/'docs/research/mr_pbe/pi_virtual_cas/source_inputs').glob('*.xyz'):paths.add(str(p.relative_to(root)))
 for n in ['README.md','jcp_reference_mc.tex','jcp_reference_mc_si.tex','jcp_additional_results.tex','jcp_additional_si.tex','jcp_reference_mc.bib']:paths.add('manuscript/'+n)
 for p in paths:assert (root/p).is_file(),p
 # The article's selected data list excludes unrelated research comparisons.
 for p in paths:
  assert all(t not in p.lower() for t in ['b3lyp','tda_inputs','additional_controls','local_gradient','h20_parallel_scaled'])
 sha=lambda b:hashlib.sha256(b).hexdigest();checks={}
 dest=root/'manuscript/jcp_reference_mc_data.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for name in sorted(paths):
   content=(root/name).read_bytes();checks[name]=sha(content);z.writestr(name,content)
  content=json.dumps(data,indent=2).encode()+b'\n';z.writestr('data_sources.json',content);checks['data_sources.json']=sha(content)
  z.writestr('CONTENTS_SHA256.json',json.dumps(checks,indent=2)+'\n')
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  for name,digest in checks.items():assert sha(z.read(name))==digest
 print('Final article data delivery: PASS',len(paths),'files',dest.stat().st_size,'bytes')


if __name__=='__main__':main()
