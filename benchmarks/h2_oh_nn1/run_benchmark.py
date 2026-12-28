"""Same-PES NN1 H2 + OH benchmark using the existing molecular owners.

Run only on the verified Mac Studio. Checkpoints are immutable inputs on
resume. The published neural-network weights and potential are unmodified;
the Fortran directory macro and an equivalent standard RESHAPE declaration
are configured for compilation with gfortran.
"""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import pickle
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((ROOT / 'packages').glob('*/src'))]
sys.path.insert(0, str(ROOT / 'benchmarks/clary_tunneling'))

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import root
from qualify_public_pes import BOHR_ANG, EH_KCAL, gradient, hessian as hessian
from start_molecular_rates import modes, rigid_basis
from qualify_pas_hch4 import Provider, native_metric_jet, serial, CM_PER_HARTREE
from matrix_smith import write_reaction_path_build_sections_from_cartesian
from matrix_trinity import TransitionStateField, solve_transition_state_normal_form
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity.ground_state_energy import saddle_channel_ground_energy

SOURCE_COMMIT = 'b2d27eae98deb051a897de7a1f783f3a965a64eb'
MASS = np.array([15.99491461957, 1.00782503223, 1.00782503223, 1.00782503223])
SYMBOLS = ('O', 'H', 'H', 'H')


def verified_host():
    name = subprocess.check_output(['scutil', '--get', 'ComputerName'], text=True).strip()
    if name != 'Mac Studio di Vincenzo':
        raise RuntimeError('This numerical benchmark must run on verified Mac Studio')
    return name


def save(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(serial(data), indent=2) + '\n')
    temporary.replace(path)


class NN1:
    """Author's double-precision energy interface, Cartesian input in angstrom."""

    def __init__(self, source, build):
        verified_host()
        source, build = source.resolve(), build.resolve()
        self.source, self.build, self.calls = source, build, 0
        build.mkdir(parents=True, exist_ok=True)
        files = [source/'pes/energy_oh3.F', *sorted((source/'pes').glob('*.txt'))]
        self.hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in files}
        prepared = (source/'pes/energy_oh3.F').read_text().splitlines()
        prepared[0] = '#define pesdir "' + str((source/'pes').resolve()) + '/"'
        configured = build/'energy_oh3.F'
        code = '\n'.join(prepared) + '\n'
        # The author's Intel compiler accepts flattened rank-two parameter
        # initialization. RESHAPE expresses the identical column-major table
        # in standard Fortran for gfortran; no potential coefficients change.
        code = code.replace('bondidx(4,4)=[-1,1,2,3,1,-1,4,5,2,4,-1,6,3,5,6,-1]',
            'bondidx(4,4)=reshape([-1,1,2,3,1,-1,4,5,2,4,-1,6,3,5,6,-1],[4,4])')
        configured.write_text(code)
        libpath = build/'nn1.dylib'
        identity = hashlib.sha256(configured.read_bytes()).hexdigest()
        tag = build/'build_identity.json'
        if not libpath.exists() or not tag.exists() or json.loads(tag.read_text())['configured_sha256'] != identity:
            command = ['gfortran', '-O2', '-cpp', '-ffixed-line-length-none',
                       '-std=legacy', '-fno-automatic', '-fPIC', '-dynamiclib',
                       str(configured), '-framework', 'Accelerate', '-o', str(libpath)]
            subprocess.run(command, cwd=build, check=True)
            save(tag, dict(command=command, configured_sha256=identity,
                           source_commit=SOURCE_COMMIT, original_source_sha256=self.hashes))
        self.library = ctypes.CDLL(str(libpath))
        self.function = self.library.dpotdriva_
        self.function.argtypes = [ctypes.POINTER(ctypes.c_int),
            np.ctypeslib.ndpointer(dtype=np.float64, flags='F_CONTIGUOUS'),
            np.ctypeslib.ndpointer(dtype=np.float64, flags='F_CONTIGUOUS')]

    def hartree(self, xyz):
        xyz = np.asarray(xyz, float)
        if xyz.shape != (4, 3) or not np.all(np.isfinite(xyz)):
            raise ValueError('four finite Cartesian positions required')
        r = np.asfortranarray([[np.linalg.norm(xyz[i]-xyz[j])/BOHR_ANG
                               for i in range(3) for j in range(i+1, 4)]], dtype=float).T.copy(order='F')
        value = np.zeros(1, dtype=float, order='F')
        self.function(ctypes.byref(ctypes.c_int(1)), r, value)
        self.calls += 1
        if not np.isfinite(value[0]):
            raise ValueError('nonfinite NN1 energy')
        return float(value[0])

    def __call__(self, xyz):
        return self.hartree(xyz)*EH_KCAL


def stationary(pes, output):
    target = output/'stationary.json'
    if target.exists():
        return json.loads(target.read_text())
    records = []
    for line in (pes.source/'test/OH3-AB-IRC').read_text().splitlines():
        columns = line.split()
        records.append((float(columns[0]), np.array([[float(v) for v in columns[4+4*i:7+4*i]]
                                                     for i in range(4)])*BOHR_ANG))
    xyz = min(records, key=lambda p: abs(p[0]))[1]
    xyz[:, 2] = 0.
    xyz -= np.average(xyz, axis=0, weights=MASS)
    frame = null_space(rigid_basis(xyz, MASS).T)/np.repeat(np.sqrt(MASS), 3)[:, None]

    def force(q):
        point = xyz+(frame@q).reshape(4, 3)
        return frame.T@gradient(lambda x: pes(x.reshape(4, 3)), point.ravel(), h=3e-5)

    solved = root(force, np.zeros(6), tol=1e-9)
    position = xyz+(frame@solved.x).reshape(4, 3)
    residual = float(np.max(abs(force(solved.x))))
    frequency, vectors = modes(pes, position, MASS, step=.001)
    if residual > 1e-5 or np.count_nonzero(frequency < 0) != 1:
        raise ValueError(f'NN1 saddle not qualified: residual {residual}, frequencies {frequency}')
    separated = np.array([[0., 0., 0.], [0., .97, 0.], [20., 0., 0.], [20.74, 0., 0.]])

    def fragments(radii):
        p = separated.copy(); p[1, 1] = radii[0]; p[3, 0] = 20.+radii[1]
        return p

    from scipy.optimize import minimize
    reactant = minimize(lambda r: pes(fragments(r)), [.97, .742], method='Nelder-Mead',
                        options={'xatol':1e-11, 'fatol':1e-12})
    rxyz = fragments(reactant.x)
    renergy = pes.hartree(rxyz)
    data = dict(compute_host=verified_host(), source_commit=SOURCE_COMMIT,
                source_sha256=pes.hashes, coordinates_angstrom=position,
                saddle_energy_hartree=pes.hartree(position), reactant_energy_hartree=renergy,
                barrier_kJ_mol=(pes.hartree(position)-renergy)*2625.4996394799,
                signed_frequencies_cm=frequency, mass_weighted_modes=vectors,
                gradient_residual_kcal_per_A_sqrt_amu=residual,
                reactant_geometry_angstrom=rxyz, reactant_bonds_angstrom=reactant.x,
                symmetry_group='Cs', energy_zero='NN1 separated OH + H2; no barrier shift',
                function_evaluations=pes.calls)
    save(target, data)
    print('stationary', data['barrier_kJ_mol'], frequency, flush=True)
    return serial(data)


def definition(position, output):
    xyzfile, xyzin = output/'saddle.xyz', output/'saddle.xyzin'
    xyzfile.write_text('4\nNN1 common Cs reactive channel\n' + '\n'.join(
        a+' '+' '.join(map(str, r)) for a, r in zip(SYMBOLS, position))+'\n')
    return write_reaction_path_build_sections_from_cartesian(xyzfile, xyzin, symmetry_group='Cs')


def saddle_field(pes, data, output):
    target = output/'saddle_field.npz'
    if target.exists():
        return dict(np.load(target))
    position = np.asarray(data['coordinates_angstrom'])
    frequency = np.asarray(data['signed_frequencies_cm'])
    vectors = np.asarray(data['mass_weighted_modes'])
    d = definition(position, output)
    provider = Provider(pes, position, frequency, vectors, 'internal', d, masses=MASS)
    scans = []
    for step in (.04, .06, .08):
        path = output/f'saddle_displaced_{step:.2f}.pickle'
        if path.exists():
            scan = pickle.loads(path.read_bytes())
        else:
            scan = provider.acquire(np.zeros(6), step, primary=range(1, 6))
            path.write_bytes(pickle.dumps(scan))
        scans.append(scan)
        print('saddle derivative step', step, dict(provider.packet_calls), flush=True)
    metric = native_metric_jet(provider)
    fields, controls = [], []
    for i in range(2):
        h1, h2 = (.04, .06, .08)[i:i+2]
        tensors = {key: np.nan_to_num((h2*h2*scans[i][key]-h1*h1*scans[i+1][key])/(h2*h2-h1*h1))
                   for key in ('cubic', 'quartic')}
        field = SonicVPT2Input(scans[i]['reference_hessian']/CM_PER_HARTREE,
            tensors['cubic']/CM_PER_HARTREE, tensors['quartic']/CM_PER_HARTREE,
            *metric, 'semidiagonal_model')
        nf = solve_transition_state_normal_form(TransitionStateField.from_trinity(field,
            barrier_energy_cm=(data['saddle_energy_hartree']-data['reactant_energy_hartree'])*CM_PER_HARTREE,
            basis_id='NN1:SMITH:Cs'), resonance_window_cm=100.)
        ground = [saddle_channel_ground_energy(nf, action) for action in (-1., 0., 1.)]
        controls.append(dict(steps=[h1,h2], ground_by_action_cm=ground,
                             signed_frequencies_cm=nf.field.signed_frequencies_cm))
        fields.append(dict(hessian=scans[i]['reference_hessian'], **tensors))
        (output/f'normal_form_{i}.pickle').write_bytes(pickle.dumps(nf))
        print('normal form', i, controls[-1], flush=True)
    delta = np.array(controls[1]['ground_by_action_cm'])-controls[0]['ground_by_action_cm']
    save(output/'saddle_field_controls.json', dict(controls=controls,
         ground_action_step_difference_cm=delta, metric_definition='inverse GIC jet with G/G1/G2 and scalar',
         maximum_common_symmetry='Cs', automatic_rank=d.rank, derivative_packets=dict(provider.packet_calls),
         four_distinct_quartics='explicit semidiagonal_model closure', function_evaluations=pes.calls))
    if np.max(abs(delta)) > 10.:
        raise ValueError('saddle derivative controls exceed 10 cm^-1; no rates certified')
    result = dict(**fields[0], **dict(zip(('G','G1','G2','scalar'), metric)),
                  coordinates_angstrom=position, frequencies_cm=frequency, vectors=vectors)
    np.savez_compressed(target, **result)
    return result


def reaction_path(pes, data, output, *, branches=(0,-1,1)):
    """Physical mass-weighted IRC and native curvilinear transverse fields."""
    from dataclasses import replace
    from scipy.optimize import linear_sum_assignment
    from h_ch4_internal_path import adaptive_irc
    from complete_hch4_fields import acquire
    from matrix_gf.tunneling_path import internal_path_geometry
    position = np.asarray(data['coordinates_angstrom'])
    f = np.asarray(data['signed_frequencies_cm'])
    v = np.asarray(data['mass_weighted_modes'])
    roots = np.repeat(np.sqrt(MASS), 3)
    direction = v[:, 0].copy()
    def progress(x):
        return np.linalg.norm(x[2]-x[3])-np.linalg.norm(x[0]-x[2])
    if progress(position+(direction/roots*.001).reshape(4,3)) < progress(position):
        direction *= -1
    d = definition(position, output)
    folder = output/'path'; folder.mkdir(exist_ok=True)
    arcs = [.01,.03,.06,.10,.15,.22,.32,.45,.60,.80,1.,1.3,1.6,2.]
    rows = []
    initial = dict(np.load(output/'saddle_field.npz'))
    # The stationary curvature uses the same cubic and metric as SCTST.
    p0 = Provider(pes, position, f, v, 'internal', d, masses=MASS)
    geom0 = internal_path_geometry(np.zeros(6), initial['hessian']/CM_PER_HARTREE,
        initial['G'], initial['G1'], cubic_hartree=initial['cubic']/CM_PER_HARTREE)
    status=output/('path_status.json' if branches==(0,-1,1) else 'path_products_status.json')
    for branch in branches:
        if branch:
            solution = folder/f'irc_{branch:+d}.pickle'
            if solution.exists():
                sol = pickle.loads(solution.read_bytes())
            else:
                sol, _ = adaptive_irc(pes,position,MASS,direction,branch,length=2.04,
                    max_step=.03,rtol=1e-7,atol=1e-9,gradient_stop=1e-5,
                    maximum_rhs_calls=15000,return_partial_on_budget=True)
                solution.write_bytes(pickle.dumps(sol))
            nodes = [s for s in arcs if s <= sol.t[-1]]
        else:
            nodes = [0.]
        last = roots[:,None]*p0.jacobian(np.zeros(6))@geom0.transverse_modes/BOHR_ANG
        for s in nodes:
            arc = branch*s; target = folder/f'node_{arc:+.5f}.npz'
            if target.exists():
                old = dict(np.load(target)); last = old['vectors']; rows.append(dict(file=target.name,arc=arc)); continue
            if not branch:
                point = position; base = p0; geom = geom0
            else:
                point = (sol.sol(s)/roots).reshape(4,3)
                frame = null_space(rigid_basis(point,MASS).T)
                base = Provider(pes,point,np.full(6,1000.),frame,'internal',d,masses=MASS)
                packet = base.packet(np.zeros(6),2)
                gm = native_metric_jet(base)
                geom = internal_path_geometry(packet['gradient']/CM_PER_HARTREE,
                    packet['hessian']/CM_PER_HARTREE,gm[0],gm[1],path_tolerance=1e-5)
            a = base.jacobian(np.zeros(6))
            cart = roots[:,None]*a@geom.transverse_modes/BOHR_ANG
            order = linear_sum_assignment(-abs(last.T@cart))[1]
            cart = cart[:,order]
            phase = np.where(np.sum(last*cart,axis=0)<0,-1.,1.)
            cart *= phase[None,:]; last = cart
            geom = replace(geom,frequencies_cm=geom.frequencies_cm[order],
                curvature_components=geom.curvature_components[order]*phase,
                transverse_modes=geom.transverse_modes[:,order]*phase[None,:])
            tangent = roots*(a@geom.tangent)/BOHR_ANG
            # Full local realization is retained; active bath coordinates
            # hold the reaction displacement fixed during transverse VPT2.
            bath = Provider(pes,point,np.r_[abs(f[0]),geom.frequencies_cm],
                np.column_stack((tangent,cart)),'internal',d,masses=MASS)
            fields = acquire(bath,range(1,6),arc=arc,coordinates_angstrom=point,
                electronic_cm=(pes.hartree(point)-data['reactant_energy_hartree'])*CM_PER_HARTREE,
                vectors=cart,tangent=tangent,
                curvature_components=geom.curvature_components,
                geometric_frequencies_cm=geom.frequencies_cm)
            if fields['hdc_status'] != 'positive anchors':
                save(status,dict(status='unqualified transverse field',arc=arc,
                    reason=fields['hdc_status'],completed=rows))
                raise ValueError(f'path anharmonic field unqualified at {arc}: '+fields['hdc_status'])
            np.savez_compressed(target,**fields)
            rows.append(dict(file=target.name,arc=arc))
            save(status,dict(status='running',completed=rows))
            print('path field',arc,'frequencies',geom.frequencies_cm,'ZPE',fields['zero_point_cm'],flush=True)
    rows.sort(key=lambda r:r['arc'])
    save(status,dict(status='complete declared branch acquisition',completed=rows,branches=branches,
        source_sha256=pes.hashes,negative_frequencies_clipped=False,new_electronic_calculations=0,
        compute_host=verified_host()))


def sam_path(pes, data, output):
    """Remove the geometric periodic torsion, retaining four native SAMs."""
    from scipy.optimize import linear_sum_assignment
    from h_ch4_internal_path import adaptive_irc
    from complete_hch4_fields import acquire
    from matrix_gf.tunneling_path import internal_path_geometry
    from matrix_gf.local_lam import conditional_metric_jet
    position = np.asarray(data['coordinates_angstrom']); roots=np.repeat(np.sqrt(MASS),3)
    f=np.asarray(data['signed_frequencies_cm']);v=np.asarray(data['mass_weighted_modes'])
    d=definition(position,output)
    phase_ids=[i for i,g in enumerate(d.gics) if g.family=='TORSION']
    if len(phase_ids)!=1:raise ValueError('exactly one geometric torsion is required for this case')
    from matrix_smith.local_torsion import build_local_torsion_section
    ids={p.identifier:p for p in d.primitives}
    terms=d.gics[phase_ids[0]].coefficients
    if len(terms)!=1 or ids[terms[0][0]].function!='D':
        raise ValueError('a separately qualified physical torsion is required')
    # Do not repeat the unqualified identification of a dihedral coordinate
    # with an ordinary physical rotor. Keep historical outputs diagnostic.
    build_local_torsion_section(d,position,MASS,
        central_bonds=[ids[terms[0][0]].atoms[1:3]])
    lam=phase_ids[0];active=np.array([i for i in range(6) if i!=lam])
    folder=output/'path_sam';folder.mkdir(exist_ok=True)
    oldfolder=output/'path';oldfolder.mkdir(exist_ok=True)
    initial=dict(np.load(output/'saddle_field.npz'))
    direction=v[:,0].copy()
    def progress(x):return np.linalg.norm(x[2]-x[3])-np.linalg.norm(x[0]-x[2])
    if progress(position+(direction/roots*.001).reshape(4,3))<progress(position):direction*=-1
    arcs=[.01,.03,.06,.10,.15,.22,.32,.45,.60,.80,1.,1.3,1.6,2.]
    rows=[];center_vectors=None
    for branch in (0,-1,1):
        if branch:
            checkpoint=oldfolder/f'irc_{branch:+d}.pickle'
            if checkpoint.exists():sol=pickle.loads(checkpoint.read_bytes())
            else:
                sol,_=adaptive_irc(pes,position,MASS,direction,branch,length=2.04,
                    max_step=.03,rtol=1e-7,atol=1e-9,gradient_stop=1e-5,
                    maximum_rhs_calls=15000,return_partial_on_budget=True)
                checkpoint.write_bytes(pickle.dumps(sol))
            nodes=[s for s in arcs if s<=sol.t[-1]]
            last=center_vectors
        else:nodes=[0.];last=None
        for s in nodes:
            arc=branch*s;target=folder/f'node_{arc:+.5f}.npz'
            if target.exists():
                old=dict(np.load(target));last=old['vectors'];rows.append(dict(arc=arc,file=target.name))
                if not branch:center_vectors=last
                continue
            point=position if not branch else (sol.sol(s)/roots).reshape(4,3)
            frame=null_space(rigid_basis(point,MASS).T)
            base=Provider(pes,point,np.full(6,1000.),frame,'internal',d,masses=MASS)
            p=base.packet(np.zeros(6),2);T=np.linalg.inv(base.K)
            def embed(q):
                allq=np.zeros(6);allq[active]=q;return T@allq
            def jacobian(q):return (base.jacobian(embed(q))@T)[:,active]
            metric=conditional_metric_jet(jacobian,MASS,5)
            force=(T.T@p['gradient'])[active]/CM_PER_HARTREE
            H=(T.T@p['hessian']@T)[np.ix_(active,active)]/CM_PER_HARTREE
            options={}
            if not branch:
                # Re-express the acquired saddle cubic in the same frozen GIC
                # coordinates before taking the stationary curvature limit.
                origin=Provider(pes,position,f,v,'internal',d,masses=MASS)
                transform=np.linalg.inv(origin.K)[:,active]
                C=np.einsum('ijk,ia,jb,kc->abc',initial['cubic'],transform,transform,transform)/CM_PER_HARTREE
                force=np.zeros(5);options['cubic_hartree']=C
            geom=internal_path_geometry(force,H,metric[0],metric[1],path_tolerance=1e-5,**options)
            J=(base.jacobian(np.zeros(6))@T)[:,active]
            cart=roots[:,None]*J@geom.transverse_modes/BOHR_ANG
            order=np.arange(4) if last is None else linear_sum_assignment(-abs(last.T@cart))[1]
            cart=cart[:,order];phase=np.ones(4) if last is None else np.where(np.sum(last*cart,axis=0)<0,-1.,1.)
            cart*=phase[None,:];last=cart
            if not branch:center_vectors=cart
            tangent=roots*(J@geom.tangent)/BOHR_ANG
            # A pure geometric phase direction is removed, with an arbitrary
            # finite coordinate scale; no negative SAM frequency is repaired.
            torsion=roots*(base.jacobian(np.zeros(6))@T[:,lam]);torsion/=np.linalg.norm(torsion)
            frequencies=geom.frequencies_cm[order]
            bath=Provider(pes,point,np.r_[abs(f[0]),1000.,frequencies],
                np.column_stack((tangent,torsion,cart)),'internal',d,masses=MASS)
            fields=acquire(bath,range(2,6),arc=arc,coordinates_angstrom=point,
                electronic_cm=(pes.hartree(point)-data['reactant_energy_hartree'])*CM_PER_HARTREE,
                vectors=cart,tangent=tangent,
                curvature_components=geom.curvature_components[order]*phase,
                geometric_frequencies_cm=frequencies)
            # Inverse conditional phase metric with all remaining internal
            # coordinates fixed; the DVR owner uses this physical inertia.
            Jphase=base.jacobian(np.zeros(6))@T[:,lam]
            phase_inertia=float(np.sum(np.repeat(MASS,3)*Jphase**2))
            fields['phase_inertia_amu_A2']=phase_inertia
            if fields['hdc_status']!='positive anchors':
                save(output/'sam_path_status.json',dict(status='unqualified SAM field',arc=arc,reason=fields['hdc_status'],completed=rows))
                raise ValueError(fields['hdc_status'])
            np.savez_compressed(target,**fields);rows.append(dict(arc=arc,file=target.name))
            save(output/'sam_path_status.json',dict(status='running',completed=rows))
            print('four-SAM field',arc,'frequencies',frequencies,'ZPE',fields['zero_point_cm'],flush=True)
    rows.sort(key=lambda r:r['arc'])
    save(output/'sam_path_status.json',dict(status='complete four-SAM finite path',completed=rows,
        removed_coordinate=d.gics[lam].name,negative_SAM_frequencies_clipped=False,
        source_sha256=pes.hashes,new_electronic_calculations=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('stationary', 'field', 'path', 'sam_path','path_products'), default='field')
    args = parser.parse_args()
    verified_host(); args.output.mkdir(parents=True, exist_ok=True)
    pes = NN1(args.source, args.output/'build')
    data = stationary(pes, args.output)
    if args.stage in ('field','path','sam_path','path_products'):
        saddle_field(pes, data, args.output)
    if args.stage == 'path':
        reaction_path(pes,data,args.output)
    if args.stage == 'sam_path':
        sam_path(pes,data,args.output)
    if args.stage == 'path_products':
        reaction_path(pes,data,args.output,branches=(0,1))


if __name__ == '__main__':
    main()
