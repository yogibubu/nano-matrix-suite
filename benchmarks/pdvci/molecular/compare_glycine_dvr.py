"""PDVCI versus TRINITY's molecular two-coordinate DVR on a common metric."""
import bootstrap  # noqa: F401
import json
from itertools import product
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.linalg import eigh,block_diag
from matrix_pdvci import ContractedModeBasis,ProductOperator,ProductTerm,save_mode_archive
from matrix_pdvci import DressedSelectionSettings,solve_dressed_selected_vci,second_order_effective_property

HERE=Path(__file__).resolve().parent


def run():
    data=np.load(HERE/'glycine_dvr_galerkin.npz')
    info=json.loads((HERE/'glycine_dvr_preparation.json').read_text()); nt=info['torsion_grid'];nb=info['bath_occupations']
    s=data['overlap'];h=data['hamiltonian'];ps=data['properties']
    whitening=[]
    for i in range(nt):
        e,u=eigh(s[i*nb:(i+1)*nb,i*nb:(i+1)*nb])
        whitening.append((u*e**-.5)@u.conj().T)
    w=block_diag(*whitening)
    assert np.max(abs(w.conj().T@s@w-np.eye(nt*nb)))<1e-12
    ho=w.conj().T@h@w;po=[w.conj().T@p@w for p in ps]
    et,ut=eigh(ho[::nb,::nb])
    transform=np.kron(ut,np.eye(nb))
    hmodal=transform.conj().T@ho@transform
    pmodal=[transform.conj().T@p@transform for p in po]
    egrid,cgrid=eigh(h,s,subset_by_index=(0,7))
    sgrid=sum(abs(cgrid.conj().T@p@cgrid)**2 for p in ps)
    np.testing.assert_allclose(egrid,data['reference_energies_cm'],atol=1e-9)
    np.testing.assert_allclose(sgrid[0],np.sum(abs(data['reference_ground_moments_au'])**2,axis=1),atol=1e-11)
    rows=[]
    for retained in (16,24,32):
        size=retained*nb;matrix=hmodal[:size,:size];properties=[p[:size,:size] for p in pmodal]
        ops0={'identity':np.eye(retained),'h1d_cm':np.diag(et[:retained])}
        bathenergy=np.real(np.diag(hmodal)[:nb])-et[0]
        if np.any(np.diff(bathenergy)<0):raise ValueError('bath reference levels unordered')
        ops1={'identity':np.eye(nb),'h1d_cm':np.diag(bathenergy)}
        terms=[];pterms=[[] for _ in properties]
        for b in range(nb):
            for c in range(nb):
                unit=np.zeros((nb,nb));unit[b,c]=1
                key=f'e_{b}_{c}';ops1[key]=unit
                block=f'h_{b}_{c}';ops0[block]=matrix.reshape(retained,nb,retained,nb)[:,b,:,c]
                terms.append(ProductTerm(1.,((0,block),(1,key))))
                for component,prop in enumerate(properties):
                    block=f'p{component}_{b}_{c}';ops0[block]=prop.reshape(retained,nb,retained,nb)[:,b,:,c]
                    pterms[component].append(ProductTerm(1.,((0,block),(1,key))))
        modes=(ContractedModeBasis('glycine torsion','periodic-DVR',et[:retained],retained,retained,nt,ops0),
               ContractedModeBasis('transverse bath','contracted-HO',bathenergy,nb,nb,16,ops1))
        ham=ProductOperator(modes,tuple(terms));observables=tuple(ProductOperator(modes,tuple(t)) for t in pterms)
        states=tuple(product(range(retained),range(nb)))
        np.testing.assert_allclose(ham.sparse_matrix(states).toarray(),matrix,atol=1e-10)
        for op,expected in zip(observables,properties):
            np.testing.assert_allclose(op.sparse_matrix(states).toarray(),expected,atol=1e-12)
        e,c=eigh(matrix,subset_by_index=(0,7));sf=sum(abs(c.conj().T@p@c)**2 for p in properties)
        initial=tuple(states[i] for i in np.argsort(np.real(np.diag(matrix)))[:12])
        t=perf_counter();r=solve_dressed_selected_vci(ham,states,initial,
            settings=DressedSelectionSettings(roots=8,maximum_iterations=80,promotion_batch=8,
                energy_score_threshold_cm=.003,wavefunction_weight_threshold=1e-6,
                property_strength_threshold=3e-8,workers=4),selection_properties=observables)
        elapsed=perf_counter()-t;v=r.variational_eigenvectors
        sp=sum(abs(v.conj().T@second_order_effective_property(p,r.wave_operator)@v)**2 for p in properties)
        row=dict(torsion_modals=retained,bath_modals=nb,dimension=size,selected=len(r.variational_indices),
            converged=r.converged,seconds=elapsed,full_gap_cm=float(e[1]-e[0]),pdvci_gap_cm=float(r.energies_cm[1]-r.energies_cm[0]),
            max_level_error_cm=float(max(abs(r.energies_cm-e))),max_strength_error_au=float(np.max(abs(sp-sf))),
            contraction_max_gap_error_cm=float(max(abs((e-e[0])-(egrid-egrid[0])))),
            full_strengths_au=sf.tolist(),pdvci_strengths_au=sp.tolist(),
            contraction_max_strength_error_au=float(np.max(abs(sf-sgrid))))
        rows.append(row);print(json.dumps({k:v for k,v in row.items() if not isinstance(v,list)}),flush=True)
        if retained==32:
            folder=HERE/'glycine_contracted';folder.mkdir(exist_ok=True)
            for i,m in enumerate(modes):save_mode_archive(folder/f'mode_{i}.npz',m)
            def pack(terms):return [dict(coefficient=[complex(t.coefficient).real,complex(t.coefficient).imag],factors=t.factors) for t in terms]
            (folder/'operators.json').write_text(json.dumps(dict(states=states,hamiltonian=pack(terms),properties=[pack(t) for t in pterms]),indent=2)+'\n')
    (HERE/'glycine_dvr_comparison.json').write_text(json.dumps(dict(preparation=info,
        reference='matrix_trinity.torsional_bath.solve_torsion_one_bath, full Galerkin metric and measure',
        reference_gap_cm=float(egrid[1]-egrid[0]),results=rows),indent=2)+'\n')

if __name__=='__main__':run()
