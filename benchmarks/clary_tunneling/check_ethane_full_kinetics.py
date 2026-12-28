"""Replays of the complete-tail channel quadrature using frozen inputs only."""
import argparse,json,pickle,subprocess
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import propagate_ethane_full_occupation as full


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Verified Mac Studio required')
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['reference','exact-band']);p.add_argument('--order',type=int,default=256);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    ROOT=full.ROOT;out=full.OUT/f'control_{a.phase}_q{a.order}';out.mkdir(exist_ok=True);cache=out/'states';cache.mkdir(exist_ok=True)
    d=pickle.loads((ROOT/'ethane_kinetic_source/prepared_inputs.pickle').read_bytes())['inputs'][0]
    if a.phase=='reference':states=d['states'];path_model='shifted_anchor'
    else:states=np.load(full.OUT/'eta_0p25/exact_normalization_anchor.npz')['states'];path_model='full'
    jobs=[(i,n,str(cache))for i,n in enumerate(states)]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=full.initialize_worker,initargs=(a.order,4,.25,path_model))as pool:
        list(pool.map(full.one_state,jobs,chunksize=8))
    thermal=np.array([np.load(cache/f'{i:07d}.npz')['thermal']for i in range(len(states))])
    np.savez_compressed(out/'thermal.npz',states=states,thermal=thermal)
    if a.phase=='reference':
        old=sum(np.load(p)['thermal'] for p in (ROOT/'ethane_kinetic_source/thermal').glob('channel_*.npz'))/3.
        if old.shape[1]==1:
            current=thermal[:,1:2,:];names=['SCTST+SCT']
        else:old=old[:,[0,3],:];current=thermal;names=['SCT','SCTST+SCT']
        relative=(current.sum(axis=0)/old.sum(axis=0)-1)
        r=dict(temperatures_K=d['T'].tolist(),methods=names,relative_change=relative.tolist(),
            maximum_absolute_change=float(np.max(abs(relative))),reference='archived full 210-channel thermal integrals, 10 cm-1 Simpson energy grid',
            new='same archived potentials and cores, Gaussian energy quadrature, analytic unit-transmission end',
            source_PES_calls=0)
        (out/'comparison.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
    else:print('EXACT_BAND_CHANNELS',len(states),flush=True)


if __name__=='__main__':main()
