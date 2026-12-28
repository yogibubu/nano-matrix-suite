"""Finish disjoint pending channel work on additional cores of the same host.

Workers visit the pending states in reverse order and publish completed
checkpoints atomically. Existing main workers skip them when they reach them.
The numerical function and its input ordering are unchanged.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,os,subprocess
import numpy as np
import propagate_ethane_full_occupation as full


def work(item):
    i,state,original,temporary=item;target=Path(original)/f'{i:07d}.npz'
    if target.exists():return i
    full.one_state((i,state,temporary))
    (Path(temporary)/f'{i:07d}.npz').replace(target)
    return i


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Verified Mac Studio required')
    p=argparse.ArgumentParser();p.add_argument('--order',type=int,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    folder=full.OUT/f'full_eta0.25_q{a.order}_s4';data=np.load(folder/'occupation_measure.npz');states=data['states'];energies=data['energies_cm'];original=folder/'states'
    temporary=folder/f'assisted_{os.getpid()}';temporary.mkdir()
    ids=np.argsort(energies,kind='stable')[::-1]
    jobs=[(int(i),states[i],str(original),str(temporary))for i in ids if not(original/f'{i:07d}.npz').exists()]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=full.initialize_worker,initargs=(a.order,4,.25,'full'))as pool:
        for k,i in enumerate(pool.map(work,jobs,chunksize=8)):
            if k%512==0:print('ASSISTED',k+1,'/',len(jobs),flush=True)
    temporary.rmdir()


if __name__=='__main__':main()
