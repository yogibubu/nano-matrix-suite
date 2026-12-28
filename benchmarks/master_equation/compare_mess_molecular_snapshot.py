"""Compare molecular shared-state assembly/reduction with a MESS grid snapshot.

Electronic/statistical input is supplied by MESS's unmodified library. Chemical
assembly and low-frequency elimination use the existing nano-MATRIX owners.
The shared collision kernel is intentional: this isolates assembly and solution,
not the independent accuracy of RRHO state counting or the collision law.
"""
from pathlib import Path
import sys,json,math,re,subprocess

def read_snapshot(path):
 import numpy as np
 header=None;wells=[];inner=[];outer=[];bim={};current=None
 with path.open() as stream:
  for line in stream:
   x=line.split();tag=x.pop(0)
   if tag=='HEADER':header=list(map(float,x))
   elif tag=='BIMOLECULAR':bim[int(x[0])]=float(x[1])
   elif tag=='WELL':
    w,n=int(x[0]),int(x[1]);current={'index':w,'n':n,'weight':float(x[2]),'frequency':float(x[3]),'real_weight':float(x[4]),'rho':np.zeros(n),'boltz':np.zeros(n),'kernel':np.empty((4096,3)),'kernel_chunks':[],'kernel_count':0};wells.append(current)
   elif tag=='STATE':i=int(x[0]);current['rho'][i]=float(x[1]);current['boltz'][i]=float(x[2])
   elif tag=='KERNEL':
    if current['kernel_count']==len(current['kernel']):
     current['kernel_chunks'].append(current['kernel']);current['kernel']=np.empty((4096,3));current['kernel_count']=0
    current['kernel'][current['kernel_count']]=(int(x[0]),int(x[1]),float(x[2]));current['kernel_count']+=1
   elif tag in ('INNER','OUTER'):
    current={'a':int(x[0]),'b':int(x[1]),'nos':np.zeros(int(x[2]))};(inner if tag=='INNER' else outer).append(current)
   elif tag=='NOS':current['nos'][int(x[0])]=float(x[1])
   else:raise ValueError(tag)
 for w in wells:
  w['kernel']=np.concatenate([*w.pop('kernel_chunks'),w['kernel'][:w.pop('kernel_count')]])
 return header,wells,inner,outer,bim

def snapshot_collision(ws, offsets, herz, size):
 import numpy as np
 from scipy.sparse import coo_matrix
 rows=[];cols=[];values=[]
 for w,start in zip(ws,offsets):
  data=w['kernel'];i=data[:,0].astype(np.int32);j=data[:,1].astype(np.int32)
  rates=-w['frequency']*data[:,2]/herz
  upper=rates*w['boltz'][i]/w['boltz'][j]
  off=i!=j
  rows.extend((start+i,start+j[off]));cols.extend((start+j,start+i[off]))
  values.extend((upper,rates[off]))
 return coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(size,size)).tocsc()


def prepare_snapshot_problem(path):
 import numpy as np
 from matrix_kinetics.master_equation import StateMeasure,MasterEquationBuilder
 from matrix_kinetics.master_equation.states import HC_OVER_KB_CM_K,C_CM_S
 h,ws,inner,outer,bim=read_snapshot(path);ta,ref,step,incm,herz,_,_=h
 T=HC_OVER_KB_CM_K*ta/incm
 blocks=[StateMeasure(str(w['index']+1),(ref-np.arange(w['n'])*step)/incm,np.full(w['n'],step/incm),np.log(w['rho']*step),'source zero',('RRHO','electronic')) for w in ws]
 builder=MasterEquationBuilder(blocks,T)
 for b in inner:
  idx=np.arange(len(b['nos']));builder.add_isomerization(str(b['a']+1),str(b['b']+1),idx,idx,b['nos']*incm/(2*np.pi*herz*C_CM_S))
 for b in outer:
  rate=np.zeros(ws[b['a']]['n']);k=len(b['nos']);rate[:k]=b['nos']/(2*np.pi*ws[b['a']]['rho'][:k]*herz)
  builder.add_sink(str(b['a']+1),('REACS','AN')[b['b']],rate)
 chemical=builder.build();off=np.r_[0,np.cumsum([w['n'] for w in ws])]
 bath=snapshot_collision(ws,off,herz,chemical.size)
 q=np.concatenate([w['boltz']*step for w in ws])
 sources=np.column_stack([chemical.sink_rates[name]*q/bim[j] for j,name in enumerate(chemical.sink_rates)])
 return chemical,bath,sources


def constrained_capture(equation, chemistry, ws, off, step, bim):
 import numpy as np
 from matrix_kinetics.master_equation.source_response import ConstrainedSourceSolver
 names=tuple(equation.sink_rates)
 q=np.concatenate([w['boltz']*step for w in ws])
 sources=np.column_stack([equation.sink_rates[name]*q/bim[j] for j,name in enumerate(names)])
 solver=ConstrainedSourceSolver(equation)
 result=solver.solve(sources)
 capture={}
 for j,name in enumerate(names):
  prompt={n:float(row[j]) for n,row in result.sink_fluxes.items()}
  stabilization=result.well_fluxes[:,j]
  total=float(result.source_totals[j]);loss=total-prompt[name]
  closure=abs(loss-(sum(v for n,v in prompt.items() if n!=name)+stabilization.sum()))/loss
  capture[name]={'capture_cm3_s':total,'loss_cm3_s':loss,'stabilization_cm3_s':stabilization.tolist(),'prompt_product_cm3_s':{n:v for n,v in prompt.items() if n!=name},'relative_flux_closure':float(closure),'relative_constrained_residual':float(result.relative_residuals[j]),'qualified':bool(closure<1e-10 and np.all(stabilization>=0) and all(v>=0 for n,v in prompt.items() if n!=name))}
 return capture,solver


def main():
 if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise SystemExit('verified Mac Studio required')
 root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'packages/matrix-kinetics/src'))
 sys.path.insert(0,str(Path(__file__).parent))
 import numpy as np
 from scipy.sparse.linalg import aslinearoperator
 from scipy.special import logsumexp
 from threadpoolctl import threadpool_limits
 from matrix_kinetics.master_equation import StateMeasure,MasterEquationBuilder,low_eigenvalue_reduction
 from matrix_kinetics.master_equation.network import ChemicalMasterEquation
 from matrix_kinetics.master_equation.solvers import BathCoupledEquation
 from matrix_kinetics.master_equation.collisions import ResolvedBath
 from matrix_kinetics.master_equation.states import HC_OVER_KB_CM_K,C_CM_S
 import argparse
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('folder',type=Path)
 parser.add_argument('--reference-output',default='low300.out')
 parser.add_argument('--skip-projected-modes',action='store_true',help='Compare constrained source responses without requesting approximate decay modes')
 args=parser.parse_args();folder=args.folder;reports=[]
 with threadpool_limits(limits=1):
  for path in sorted(folder.glob('snapshot_*.dat')):
   h,ws,inner,outer,bim=read_snapshot(path);ta,reference,step,incm,herz,_,_=h
   T=HC_OVER_KB_CM_K*ta/incm
   blocks=[StateMeasure(str(w['index']+1),(reference-np.arange(w['n'])*step)/incm,np.full(w['n'],step/incm),np.log(w['rho']*step),'MESS separated-reactant zero',('RRHO','electronic')) for w in ws]
   builder=MasterEquationBuilder(blocks,T)
   for b in inner:
    idx=np.arange(len(b['nos']));builder.add_isomerization(str(b['a']+1),str(b['b']+1),idx,idx,b['nos']*incm/(2*math.pi*herz*C_CM_S))
   for b in outer:
    rate=np.zeros(ws[b['a']]['n']);k=len(b['nos']);rate[:k]=b['nos']/(2*math.pi*ws[b['a']]['rho'][:k]*herz)
    builder.add_sink(str(b['a']+1),('REACS','AN')[b['b']],rate)
   chemistry=builder.build();off=np.r_[0,np.cumsum([w['n'] for w in ws])]
   bath=snapshot_collision(ws,off,herz,chemistry.size)
   equation=ChemicalMasterEquation(tuple(blocks),chemistry.generator+bath,chemistry.sink_rates,T)
   diagnostics=equation.diagnostics()
   if diagnostics['conservation_relative']>1e-10 or diagnostics['detailed_balance_relative']>1e-10:raise AssertionError(diagnostics)
   baths=[]
   for block,start,stop in zip(blocks,off[:-1],off[1:]):
    local=bath[start:stop,start:stop]
    baths.append((block.well,ResolvedBath(aslinearoperator(local),local.diagonal(),abs(local),T,block,'original MESS intrawell kernel')))
   coupled=BathCoupledEquation(chemistry,baths)
   result=None if args.skip_projected_modes else low_eigenvalue_reduction(coupled,rtol=1e-12,maximum_iterations=100)
   # MESS reports canonical populations including unrepresented low-energy
   # levels. Map discrete populations to those complete source partitions.
   factors=np.array([np.exp(logsumexp(np.log(w['boltz']))-math.log(w['real_weight'])+math.log(step)) for w in ws])
   rates=None if result is None else result.zero_frequency_rates_s1*factors[None,:]
   products={} if result is None else {name:(sink@result.state_embedding)*factors for name,sink in equation.sink_rates.items()}
   capture,_=constrained_capture(equation,chemistry,ws,off,step,bim)
   report={'snapshot':path.name,'states':equation.size,'temperature_K':float(re.search(r'snapshot_([0-9.e+-]+)K_',path.name)[1]),'internal_temperature_K':T,'diagnostics':diagnostics,'bimolecular':capture,'partition_factors':factors.tolist(),'well_rates_s-1':None if rates is None else rates.tolist(),'product_rates_s-1':{n:a.tolist() for n,a in products.items()},'reduction_valid':None if result is None else result.valid,'reduction_reason':'not requested for source-response comparison' if result is None else result.reason,'reduction_eigen_residual':None if result is None else result.eigen_residual,'fast_solve_residual':None if result is None else result.fast_solve_residual}
   reports.append(report);print(json.dumps(report),flush=True)
 reference=(folder/args.reference_output).read_text()
 comparisons=[]
 for match in re.finditer(r'Temperature = (\S+) K    Pressure = (\S+) atm\n\n(.*?)(?=\n\n)',reference,re.S):
  T,P=float(match[1]),float(match[2]);lines=match[3].splitlines();names=lines[0].split()[1:]
  table={x.split()[0]:dict(zip(names,x.split()[1:])) for x in lines[1:]}
  row=next(r for r in reports if f'_{P:g}atm.' in r['snapshot'])
  forward=row['bimolecular']['REACS']
  values={'1':forward['stabilization_cm3_s'][0],'2':forward['stabilization_cm3_s'][1],'AN':forward['prompt_product_cm3_s']['AN'],'REACS':forward['loss_cm3_s']}
  errors={n:abs(v-float(table['REACS'][n]))/abs(float(table['REACS'][n])) for n,v in values.items()}
  comparisons.append({'temperature_K':T,'pressure_atm':P,'reference_cm3_molecule_s':{n:float(table['REACS'][n]) for n in values},'ours_cm3_molecule_s':values,'relative_differences':errors,'maximum_relative_difference':max(errors.values()),'qualified':forward['qualified']})
 if len(comparisons)!=len(reports):raise ValueError('all state snapshots require a matching reference rate table')
 report={'scope':__doc__,'rows':reports,'forward_capture_comparison':comparisons,'maximum_forward_relative_difference':max(r['maximum_relative_difference'] for r in comparisons),'qualified':all(r['qualified'] and r['maximum_relative_difference']<1e-7 for r in comparisons),'separate_scope':'Projected approximate chemical modes retain their own validity flags; the constrained source-response test does not qualify dynamical eigenmodes.'}
 (folder/'shared_solver.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({'comparison':comparisons,'qualified':report['qualified']}),flush=True)
if __name__=='__main__':main()
