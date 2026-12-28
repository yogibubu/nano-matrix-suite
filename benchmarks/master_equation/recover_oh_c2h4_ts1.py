"""Finite GDV entrance-TS recovery, resuming each finished electronic job.

No DVR profile is acquired. Use only a verified Oracle host. The original
hydroxyethyl stationary checkpoints are preserved in their source campaign.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse, hashlib, json, os, re, socket, subprocess

GDV = Path('/home/enzo/gaussian_versions/gdv.j32/gdv/gdv')
BOHR = .529177210903


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def parse(log):
    text = Path(log).read_text(errors='replace'); lines = text.splitlines()
    index = max(i for i,l in enumerate(lines) if 'Standard orientation:' in l or 'Input orientation:' in l)
    rows = []
    for line in lines[index+5:]:
        if '------' in line: break
        rows.append(line)
    xyz = [[float(v) for v in row.split()[-3:]] for row in rows]
    energies = re.findall(r'E\(revDSDPBEP86D3\)\s*=\s*([-+0-9.D]+)', text)
    if not energies: raise ValueError('double-hybrid TOTAL energy missing; SCF energy is insufficient')
    freq = [float(v) for line in lines if 'Frequencies --' in line for v in line.split()[2:]]
    result = dict(total_energy_hartree=float(energies[-1].replace('D','E')),coordinates_angstrom=xyz,
        frequencies_cm=freq,normal_termination='Normal termination of Gaussian' in text,
        sha256=hashlib.sha256(Path(log).read_bytes()).hexdigest())
    if freq:
        import numpy as np
        x = np.asarray(xyz)
        negative = [i for i,l in enumerate(lines) if 'Frequencies --' in l and any(float(v)<0 for v in l.split()[2:])]
        result['imaginary_count'] = sum(v<0 for v in freq)
        if negative:
            i = negative[-1]; column = next(k for k,v in enumerate(lines[i].split()[2:]) if float(v)<0)
            j = next(j for j in range(i,i+12) if 'Atom' in lines[j] and 'AN' in lines[j])
            d = np.array([[float(v) for v in row.split()[2+3*column:5+3*column]] for row in lines[j+1:j+9]])
            b = np.zeros_like(d); b[6]=(x[6]-x[0])/np.linalg.norm(x[6]-x[0]);b[0]=-b[6]
            masses = np.array([12.,12.,1.00782503223,1.00782503223,1.00782503223,1.00782503223,15.99491461957,1.00782503223])
            # Normal-mode displacements and bond gradient in dual mass-scaled spaces.
            mode = d*np.sqrt(masses[:,None]);dual = b/np.sqrt(masses[:,None])
            result['reactive_CO_overlap'] = float(abs(np.sum(mode*dual))/(np.linalg.norm(mode)*np.linalg.norm(dual)))
            result['CO_distance_angstrom'] = float(np.linalg.norm(x[6]-x[0]))
            result['CC_distance_angstrom'] = float(np.linalg.norm(x[1]-x[0]))
    return result


def run_job(root, name, xyz, *, route, old_checkpoint=None, cores=8):
    folder = root/name; folder.mkdir(exist_ok=True)
    log = folder/'job.log'; status = folder/'status.json'
    if log.exists() and 'Normal termination of Gaussian' in log.read_text(errors='replace'):
        data = parse(log); save(status,dict(data,reused=True));return data
    if (folder/'job.gjf').exists():
        raise RuntimeError(f'{name}: unfinished job preserved; inspect checkpoint before restart')
    atom = ['C','C','H','H','H','H','O','H']
    header = f'%chk=job.chk\n%mem=12GB\n%nprocshared={cores}\n'
    if old_checkpoint is not None: header = '%oldchk='+str(old_checkpoint)+'\n'+header
    text = header+'#p revDSDPBEP86D3/gen 5D 7F NoSymm Density=Current SCF=(XQC,Conver=10,MaxCycle=256) Integral=SuperFineGrid '+route+'\n\nFinite entrance TS1 qualification\n\n0 2\n'
    text += '\n'.join(a+' '+' '.join(f'{v:.12f}' for v in row) for a,row in zip(atom,xyz))+'\n\n'
    if 'ModRedundant' in route: text += 'B 1 7 F\n\n'
    text += '@'+str(root/'jun-cc-pVTZ.gbs')+'\n\n'
    (folder/'job.gjf').write_text(text)
    scratch = folder/'scratch'; scratch.mkdir(exist_ok=True)
    env = dict(os.environ,GAUSS_SCRDIR=str(scratch),OMP_NUM_THREADS=str(cores),OPENBLAS_NUM_THREADS='1')
    print('START',name,flush=True)
    with (folder/'launcher.log').open('a') as stream:
        completed = subprocess.run([str(GDV),'job.gjf','job.log'],cwd=folder,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=21600)
    if not log.exists() or completed.returncode or 'Normal termination of Gaussian' not in log.read_text(errors='replace'):
        save(status,dict(status='incomplete',returncode=completed.returncode,checkpoint_preserved=(folder/'job.chk').exists()))
        raise RuntimeError(f'{name}: GDV did not complete; checkpoint preserved')
    data = parse(log);save(status,dict(data,reused=False));print('DONE',name,data['total_energy_hartree'],flush=True);return data


def run(root):
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('verified Oracle required')
    import numpy as np
    root = root.resolve(); root.mkdir(parents=True,exist_ok=True)
    source = json.loads((root/'sources.json').read_text())
    radii = [2.,2.2,2.4,2.6,2.8]
    plan = dict(schema='matrix.kinetics.entrance_ts_recovery.v1',host=socket.getfqdn(),
        method='revDSD-PBEP86-D3(BJ)',basis='jun-cc-pVTZ',radial_nodes_angstrom=radii,
        maximum_constrained_iterations=60,maximum_TS_iterations=80,maximum_concurrent_jobs=2,
        cores_per_job=8,memory_per_job_GB=12,additional_DVR_configurations=0,
        source_sha256=hashlib.sha256((root/'sources.json').read_bytes()).hexdigest(),
        source_checkpoint_policy='read-only; new checkpoint per job',
        selection='interior maximum of relaxed C-O energy profile; no endpoint extrapolation',
        TS_gate='exactly one imaginary frequency, C-O reactive overlap >= 0.25, C-O >=1.7 angstrom',
        user_authorization='procedi con quello che serve per la CRP di OH+C2H4')
    p = root/'plan.json'
    if p.exists() and json.loads(p.read_text()) != plan: raise ValueError('frozen plan changed')
    save(p,plan)
    c = np.asarray(source['C2H4']['coordinates_angstrom']);direction = np.array([-.3420201433,0.,.9396926208])
    oh = np.linalg.norm(np.diff(np.asarray(source['OH']['coordinates_angstrom']),axis=0)[0])
    seeds = []
    for radius in radii:
        oxygen = c[0]+radius*direction
        hydrogen = oxygen+oh*np.array([.250,.030,np.sqrt(1-.25**2-.03**2)])
        seeds.append(np.vstack((c,oxygen,hydrogen)).tolist())
    def node(item):
        i,xyz = item
        return run_job(root,f'radial_{radii[i]:.1f}',xyz,route='Opt=(ModRedundant,Tight,MaxCycles=60,MaxStep=10)')
    with ThreadPoolExecutor(max_workers=2) as pool: rows = list(pool.map(node,enumerate(seeds)))
    energy = [r['total_energy_hartree'] for r in rows]; index = int(np.argmax(energy))
    save(root/'radial_profile.json',dict(radii_angstrom=radii,results=rows,maximum_index=index))
    if index in (0,len(radii)-1): raise RuntimeError('radial maximum not bracketed; finite plan stops without adding points')
    x = rows[index]['coordinates_angstrom']
    run_job(root,'saddle_seed_hessian',x,route='Freq=NoRaman',old_checkpoint=root/f'radial_{radii[index]:.1f}/job.chk')
    result = run_job(root,'TS1',x,route='Guess=Read Opt=(TS,ReadFC,Tight,NoEigenTest,MaxCycles=80,MaxStep=10) Freq=NoRaman',old_checkpoint=root/'saddle_seed_hessian/job.chk')
    qualified = result.get('imaginary_count')==1 and result.get('reactive_CO_overlap',0)>=.25 and result.get('CO_distance_angstrom',0)>=1.7
    save(root/'TS1_qualification.json',dict(result,entrance_TS1_qualified=qualified,
        electronic_relative_reagents_kcal_mol=(result['total_energy_hartree']-sum(source[k]['double_hybrid_total_energy_hartree'] for k in ['C2H4','OH']))*627.5094740631))
    if not qualified: raise RuntimeError('TS1 failed reactive identity gate; no anharmonic acquisition launched')
    print('QUALIFIED ENTRANCE TS1',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    run(parser.parse_args().root)
