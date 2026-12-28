"""State-tracked figures of an acquired, symmetry-reduced electronic path.

Reporting never calls an electronic backend or invents intermediate energies.
Connecting segments are visual guides, not an accepted analytic DVR surface.
"""
from pathlib import Path
import hashlib
import json
import socket
import numpy as np

HARTREE_EV = 27.211386245988


def report_relaxed_dvr_path(request):
    from matrix_gaussian.td_tracking import read_td_ao_fingerprints, follow_td_ao_manifold
    if request.get('authorized_host') != socket.gethostname():
        raise RuntimeError('path reporting requires the authorized compute host')
    root = Path(request['run_directory'])
    spec = request['path_report']
    statusfile = root/'path_status.json'
    status = json.loads(statusfile.read_text())
    reduction = status.get('symmetry_reduction')
    if reduction is None or reduction.get('status') not in {None, 'PASS'}:
        raise ValueError('qualified reflection-reduced path required')
    indices = sorted(reduction['independent_indices'],
        key=lambda i: status['approved_amplitudes'][i])
    q = np.array([status['approved_amplitudes'][i] for i in indices])
    if abs(q[0]) > 1e-10 or np.any(q < -1e-10):
        raise ValueError('report requires center followed by the nonnegative branch')
    labels = spec['state_labels']
    ids = spec['reference_state_ids']
    if len(labels) != len(ids) or len(set(ids)) != len(ids):
        raise ValueError('distinct initial roots with explicit physical labels required')
    previous = None; rows = []; provenance = []
    for i, amplitude in zip(indices, q):
        path = root/'vertical_states'/f'Q{i:02d}.json'
        data = json.loads(path.read_text())
        point = status['points'][str(i)]
        if point['status'] not in {'PASS', 'REUSED_COMPLETED'} or data['result']['status'] != 'completed':
            raise ValueError('every independent point must be completed and qualified')
        if not np.allclose(data['source_coordinates_angstrom'], point['coordinates_angstrom'], atol=1e-8, rtol=0):
            raise ValueError('vertical energies and relaxed geometries do not match')
        fingerprints = root/'vertical_states'/f'Q{i:02d}'/f'point_{i:04d}'/'gaussian_state_fingerprints.npz'
        states = read_td_ao_fingerprints(fingerprints,
            ground_energy_hartree=data['source_S0_energy_hartree'],
            source_root_map=spec.get('source_root_map'),
            native_checkpoint_energies=spec.get('native_checkpoint_energies',False))
        if previous is None:
            selected = tuple(next(s for s in states if s.state_id == k) for k in ids)
            overlaps = [1.]*len(ids); phases = [1.]*len(ids)
        else:
            selected, matches = follow_td_ao_manifold(previous, states,
                minimum_overlap=spec.get('minimum_overlap', .70),
                ambiguity_margin=spec.get('ambiguity_margin', .05))
            overlaps = [m.overlap for m in matches]; phases = [m.phase for m in matches]
        previous = selected
        energies = [data['source_S0_energy_hartree']] + [s.energy_hartree for s in selected]
        rows.append(dict(Q_angstrom_sqrt_amu=float(amplitude), energies_hartree=energies,
            roots=[s.state_id for s in selected], overlaps=overlaps, phases=phases))
        provenance.extend(dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                          for p in (path, fingerprints))
        if spec.get('native_checkpoint_energies',False):
            native=Path(selected[0].source)
            provenance.append(dict(path=str(native),sha256=hashlib.sha256(native.read_bytes()).hexdigest()))
    energies = np.array([row['energies_hartree'] for row in rows])
    relative = (energies-energies[0])*HARTREE_EV
    all_labels = ['S0'] + labels
    displayed = ['S0'] + spec['display_states']
    columns = [all_labels.index(label) for label in displayed]
    output = Path(spec['output_directory']); output.mkdir(parents=True, exist_ok=True)
    np.savetxt(output/'independent_points.csv', np.column_stack([q, relative]), delimiter=',',
        header='Q_A_sqrt_amu,'+','.join(f'{label}_relative_eV' for label in all_labels), comments='')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    fig, ax = plt.subplots(figsize=(6.3, 3.8), constrained_layout=True)
    colors = ['#252525', '#1768AC', '#C55218']
    qm = np.r_[-q[:0:-1], q]
    for k, column in enumerate(columns):
        values = relative[:, column]
        ym = np.r_[values[:0:-1], values]
        ax.plot(qm, ym, color=colors[k % len(colors)], lw=1.4,
                label=spec.get('legend_labels', {}).get(all_labels[column], all_labels[column]))
        ax.scatter(q, values, s=22, color=colors[k % len(colors)], zorder=3)
        ax.scatter(-q[1:], values[1:], s=22, facecolors='white',
                   edgecolors=colors[k % len(colors)], zorder=3)
    ax.set_xlabel(r'$Q$ ($\mathrm{\AA}\sqrt{\mathrm{amu}}$)')
    ax.set_ylabel(r'$V_s(Q)-V_s(0)$ (eV)')
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.legend(frameon=False, ncol=3, loc='upper center')
    ax.axhline(0., color='.8', lw=.6, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(output/'out_of_plane_potentials.pdf')
    fig.savefig(output/'out_of_plane_potentials.png', dpi=200)
    plt.close(fig)
    result = dict(status='STATE_TRACKED_POINTS_COMPLETE',
        independent_points=len(indices), labels=all_labels, points=rows,
        branch_order_audit=audit_profile_state_order(rows,labels),
        energy_zero='each state at the common planar S0 geometry',
        path='transverse relaxation on S0 only',
        negative_branch='qualified molecular reflection; no independent QM jobs',
        excitation_energy_source='native ETran minus same-geometry SCF' if spec.get('native_checkpoint_energies',False) else 'archived tracking fingerprint',
        connecting_lines='visual guides only; not a qualified analytic DVR fit',
        sources=provenance,
        path_status_sha256=hashlib.sha256(statusfile.read_bytes()).hexdigest())
    (output/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


def audit_profile_state_order(points,excited_state_labels):
    """Distinguish character tracking from a declared adiabatic DVR branch.

    An overlap-continuous label may exchange its native energy rank at an
    avoided crossing. Such a curve is not automatically an adiabatic scalar
    PES, nor is it a qualified diabatic diagonal. This audit never reassigns
    a point or changes any energy.
    """
    labels=list(excited_state_labels);reference=None;reference_rank=None;changes=[]
    for point in points:
        roots=list(point['roots']);energies=np.asarray(point['energies_hartree'][1:],float)
        if len(roots)!=len(labels) or energies.shape!=(len(labels),) or not np.isfinite(energies).all():
            raise ValueError('complete identified excited-state branches required')
        rank=np.argsort(np.argsort(energies)).tolist()
        if reference is None:reference=roots;reference_rank=rank
        for i,label in enumerate(labels):
            if roots[i]!=reference[i] or rank[i]!=reference_rank[i]:
                changes.append(dict(state=label,Q_angstrom_sqrt_amu=point['Q_angstrom_sqrt_amu'],
                    reference_root=reference[i],tracked_root=roots[i],reference_energy_rank=reference_rank[i],tracked_energy_rank=rank[i]))
    return dict(tracking_policy='AO transition-density character continuation',
        branch_changes=changes,requires_explicit_adiabatic_or_diabatic_branch_choice=bool(changes),
        energies_modified=False,automatic_reassignment=False,
        scalar_PES_qualification_inferred=False)
