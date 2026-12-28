"""Run the finite capture checks and quadratures on their frozen compute runtime."""
import os,sys,socket,runpy
from pathlib import Path
root=Path('/Users/vincenzobarone/CodexRuns/vrc-tst-20261105')
assert socket.getfqdn().lower()=='mac-2.homenet.telecomitalia.it'
print(socket.getfqdn(),flush=True)
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path[:0]=[str(p)for p in (root/'packages').glob('*/src')]
f=root/'oh_methanol/electronic_completion';base=f/'frozen_energy';mode=sys.argv[1]
if mode=='qualify':
 script=root/'benchmarks/qualify_completed_capture.py';args=['--model',str(base/'qualified_final_completion/model.json'),'--baseline-model',str(base/'model.json'),'--observation-jets',str(f/'zaff_fit/angular40_protocol_inputs/observation_jets.npz'),'--baseline-checks',str(f/'physical_c6_checks'),'--force-probes',str(base/'completion_v3/remaining_holes.npz'),'--request',str(root/'oh_methanol/public_command/request.json'),'--output',str(base/'qualified_implementation_bound'),'--host',socket.getfqdn(),'--seed','5342921','--power','14']
else:
 script=root/'benchmarks/run_frozen_capture_flux.py';args=['--model',str(base/'qualified_implementation_bound/model.json'),'--parity',str(base/'qualified_implementation_bound/parity.json'),'--request',str(root/'oh_methanol/public_command/request.json'),'--output',str(base/(('canonical_qualified_locked16' if mode=='canonical16'else ('canonical_refined' if mode=='canonical_refined'else 'canonical_qualified_locked')) if mode.startswith('canonical')else 'resolved_qualified_'+mode)),'--host',socket.getfqdn(),'--cache',str(base/'qualified_quadrature_cache')]
 if mode in ('canonical16','canonical_refined'):args+=['--pilot-max-power','16']
 if mode in ('canonical_refined','14_refined'):
  import json
  original=root/'oh_methanol/public_command/request.json';rr=json.loads(original.read_text());rr['candidate_distances_angstrom']=sorted(set([2.5,3.,3.5,4.,4.5,5.,5.125,5.25,5.375,5.5,5.625,5.75,6.,7.,8.,10.,12.,16.,24.]));rp=base/'refined_request.json';rp.write_text(json.dumps(rr));args[args.index('--request')+1]=str(rp)
 if not mode.startswith('canonical'):args+=['--resolved','--power',mode.split('_')[0],'--step','10' if mode=='14_refined'else '20','--jmax','300']
sys.argv=[str(script)]+args
runpy.run_path(str(script),run_name='__main__')
