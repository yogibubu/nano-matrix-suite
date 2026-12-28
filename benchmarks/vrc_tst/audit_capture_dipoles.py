"""Read-only permanent-moment audit using saved fragment wavefunctions.

The quantum moments are determinant-density expectation values, not newly
computed relaxed MC-PDFT response properties. No SCF or electronic energy job.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from two_molecular_reactions import host_identity


def run(root,output):
    host=host_identity()
    from pyscf import lib
    import h5py
    from matrix_core import atomic_json_write,sha256_file
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from matrix_engines.virtual_sites import mapped_sites
    lib.num_threads(1)
    source=Path('/Users/vincenzobarone/CodexRuns/bane-generality-20261210/h2s_oh/with_fixed_radial_scans')
    data=np.load(source/'fit_root_followed/endpoints.npz');x=data['xyz'][0]
    axes=[(x[0]+x[2])/2-x[1],x[4]-x[3]];axes=[v/np.linalg.norm(v) for v in axes]
    quantum=[]
    for i in range(2):
        packet=json.loads((source/f'root_followed/fragment_{i}/result.json').read_text())
        checkpoint=Path(packet['replay_job']['source_checkpoint']);mol=lib.chkfile.load_mol(str(checkpoint))
        with h5py.File(checkpoint) as h:
            mo=h['mcscf/mo_coeff'][()];core=int(h['mcscf/ncore'][()]);ncas=int(h['mcscf/ncas'][()]);dmcas=h['mcscf/casdm1'][()]
        density=2*mo[:,:core]@mo[:,:core].T+mo[:,core:core+ncas]@dmcas@mo[:,core:core+ncas].T
        mu=(np.einsum('i,ix->x',mol.atom_charges(),mol.atom_coords())
            -np.einsum('xij,ji->x',mol.intor('int1e_r',comp=3),density))*2.541746473
        coords=mol.atom_coords()
        axis=(coords[0]+coords[2])/2-coords[1] if i==0 else coords[1]-coords[0]
        axis/=np.linalg.norm(axis)
        quantum.append(dict(checkpoint_sha256=sha256_file(checkpoint),magnitude_debye=float(np.linalg.norm(mu)),
            axial_debye=float(mu@axis),transverse_debye=float(np.linalg.norm(mu-axis*(mu@axis)))))
    models={}
    for label,path in (('original',Path('/Users/vincenzobarone/CodexRuns/bane-pivot-exppe-20261211/h2s_oh/demonstrated_procedure/physical1_field.json')),
                       ('continued',Path('/Users/vincenzobarone/CodexRuns/bane-physical-continuation-20261211/h2s_oh/physical_field.json')),
                       ('denser',root/'h2s_oh/physical_field.json')):
        model=MappedExpPEGaussianModel.from_dict(json.loads(path.read_text()))
        augmented=mapped_sites(x[None],model.recipes)[0];sites=model.model.site_atom_weights@augmented
        moments=[]
        for i in range(2):
            mask=model.model._site_fragment_ids==i
            mu=np.einsum('i,ix->x',model.model.charges_e[mask],sites[mask])*4.80320471257
            moments.append(dict(magnitude_debye=float(np.linalg.norm(mu)),axial_debye=float(mu@axes[i]),
                transverse_debye=float(np.linalg.norm(mu-axes[i]*(mu@axes[i]))),net_charge=float(model.model.charges_e[mask].sum())))
        models[label]=dict(field_sha256=sha256_file(path),moments=moments,
            axial_dipole_product=float(np.prod([v['axial_debye'] for v in moments])))
    report=dict(host=host,quantum_determinant_moments=quantum,models=models,
        reference_axial_product=float(np.prod([v['axial_debye'] for v in quantum])),
        diagnostic_only=True,electronic_energy_evaluations=0,scf_iterations=0,
        interpretation='Saved determinant moments; not relaxed MC-PDFT response moments. Gaussian widths do not change the asymptotic permanent dipoles.')
    atomic_json_write(output,report,allow_nan=False);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.root.resolve(),a.output.resolve())
