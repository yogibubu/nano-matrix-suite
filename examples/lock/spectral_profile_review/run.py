"""Reproduce both bounded synthetic examples from the committed source surface."""
from pathlib import Path
import argparse
import json
from matrix_rovib import (read_lam_rotation_surface,fit_native_spectral_profile,
    run_assignment_workflow,build_assignment_review)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--surface',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    surface=read_lam_rotation_surface(args.surface);here=Path(__file__).resolve().parent
    profile_config=json.loads((here/'profile.json').read_text())
    profile=fit_native_spectral_profile(surface,profile_config)
    config=json.loads((here/'alternatives.json').read_text())
    result=run_assignment_workflow(surface,config,checkpoint_path=args.out/'alternatives.npz')
    review=build_assignment_review(result,configuration=config,profile_result=profile)
    for name,value in [('profile_result',profile),('assignment_result',result),('review',review)]:
        (args.out/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(f"Profile converged: {profile['success']}; assignment comparison: {result['status']}")


if __name__=='__main__':main()
