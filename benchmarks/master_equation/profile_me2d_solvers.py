"""Profile the existing external molecular checks without new molecular data."""
from pathlib import Path
import cProfile,io,json,pstats,subprocess,sys


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('Verified Mac Studio required')
    root=Path(__file__).resolve().parents[2]
    sys.path[:0]=[str(root/'external-me2d'),*[str(p)for p in(root/'packages').glob('*/src')]]
    from threadpoolctl import threadpool_limits
    from compare_me2d import run_case
    out=root/'qualification/me2d_solver_20261102';out.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        for system,temp,pressure in [('chf3',1500.,1.),('nc3h7',1000.,.1)]:
            key=f'{system}_dE250_dJ20_T{temp:g}_p{pressure:g}'
            previous=json.loads((root/'qualification/me2d'/(key+'.json')).read_text())
            profile=cProfile.Profile();profile.enable()
            row=run_case(root,system,250,20,temp,pressure,previous=previous)
            profile.disable();stream=io.StringIO()
            pstats.Stats(profile,stream=stream).sort_stats('cumulative').print_stats(35)
            (out/(key+'_baseline_profile.txt')).write_text(stream.getvalue())
            (out/(key+'_baseline.json')).write_text(json.dumps(row,indent=2)+'\n')
            print(key,stream.getvalue(),flush=True)


if __name__=='__main__':main()
