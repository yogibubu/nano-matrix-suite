"""Matched ORCA TDA20 and SS-only CIS(D)33 comparisons on saved geometries.

TDA-DH uses the explicitly selected HF33/full-PBE-correlation orbital
generator and approved CTss=CUss=.33, CTos=CUos=0. It is an excitation
prescription on the parent generator, not a response derivative of the
post-SCF ground-state same-spin PBE subtraction. This distinction is kept
in the request record. Exact orbital basis blocks are imported from Gaussian.
"""
import argparse,json,os,platform,subprocess
from pathlib import Path
from pyscf.gto.basis import parse_gaussian
from fit_static_occupation_law import sha


def basis_block(path,elements):
    lines=['%basis']
    for element in sorted(elements):
        basis=parse_gaussian.load(str(path),element);lines.append(' NewGTO '+element)
        for shell in basis:
            angular,rows=shell[0],shell[1:]
            for col in range(1,len(rows[0])):
                lines.append('  '+'SPDFGHI'[angular]+' '+str(len(rows)))
                for i,row in enumerate(rows):lines.append(f'   {i+1} {row[0]:.15e} {row[col]:.15e}')
        lines.append(' end')
    lines.append('end');return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser()
    for arg in ['basis','indole_geometry','pyridine_geometry','output']:p.add_argument(arg,type=Path)
    p.add_argument('--method',choices=['TDA20','TDA33_CISD_SS33'],required=True)
    args=p.parse_args();assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    a=.20 if args.method=='TDA20' else .33
    for molecule,geometry in [('indole',args.indole_geometry),('pyridine',args.pyridine_geometry)]:
        folder=args.output/molecule/args.method;folder.mkdir(parents=True,exist_ok=True)
        atoms='\n'.join(geometry.read_text().splitlines()[2:]);elements={line.split()[0] for line in atoms.splitlines() if line.strip()}
        keywords='! TightSCF DefGrid3 NoFrozenCore'
        td=' nroots 4\n TDA true\n DoNTO true'
        dynamic=''
        if args.method!='TDA20':
            keywords+=' AutoAux'
            dynamic=' DoMP2 true\n ScalMP2C 1.0\n'
            td+='\n DCorr 1\n DoSCS true\n SCSPar 0.33, 0.0, 0.33, 0.0'
        text=keywords+'\n%pal nprocs 8 end\n%maxcore 4000\n'
        text+='%scf TolE 1e-10 MaxIter 100 end\n%method\n Method DFT\n Functional PBE\n'
        text+=f' ScalHFX {a:.2f}\n ScalDFX {1-a:.2f}\n ScalGGAC 1.0\n ScalLDAC 1.0\n'+dynamic+'end\n'
        if dynamic:text+='%mp2\n DoSCS true\n PS 0.0\n PT 0.33\nend\n'
        text+='%tddft\n'+td+'\nend\n'+basis_block(args.basis,elements)+'\n* xyz 0 1\n'+atoms+'\n*\n'
        inp=folder/'calculation.inp'
        if inp.exists():assert inp.read_text()==text
        else:inp.write_text(text)
        request=dict(driver_sha256=sha(Path(__file__)),host=platform.node(),method=args.method,molecule=molecule,
                     basis='jun-cc-pVTZ',basis_sha256=sha(args.basis),geometry_sha256=sha(geometry),input_sha256=sha(inp),
                     HF_exchange=a,PBE_exchange=1-a,parent_PBE_correlation=1.,roots=4,processes=8,all_electron=True,
                     excited_correction=None if not dynamic else dict(CTss=.33,CTos=0.,CUss=.33,CUos=0.,global_MP2_scale=1.),
                     definition='Parent-generator TDA plus explicit CIS(D) correction; no extra ground-state MP2 shift is added to excitation energies')
        req=folder/'request.json'
        if req.exists():assert json.loads(req.read_text())==request
        else:req.write_text(json.dumps(request,indent=2)+'\n')
        log=folder/'calculation.out'
        if log.exists() and 'ORCA TERMINATED NORMALLY' in log.read_text():
            print('REUSED COMPLETED',molecule,args.method,flush=True);continue
        if log.exists():
            number=1
            while (folder/f'calculation.previous-{number}.out').exists():number+=1
            log.rename(folder/f'calculation.previous-{number}.out')
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
        print('LAUNCH',molecule,args.method,platform.node(),flush=True)
        with log.open('w') as stream:
            proc=subprocess.run(['/Users/vincenzobarone/bin/orca',str(inp)],cwd=folder,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if proc.returncode or 'ORCA TERMINATED NORMALLY' not in log.read_text():
            raise RuntimeError('ORCA did not complete; input, log and checkpoints retained: '+str(folder))
        print('COMPLETE',molecule,args.method,flush=True)


if __name__=='__main__':main()
