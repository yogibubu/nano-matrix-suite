"""Approved fixed two-stage NN fit in the original nuclear-distance chart."""
import argparse
from pathlib import Path
from compare_capture_native_nn import run

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('previous',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.previous.resolve(),a.output.resolve()/'adam',coordinates='pair-distances')
    run(a.previous.resolve(),a.output.resolve()/'lbfgs',refine_from=a.output.resolve()/'adam/nn_parent.json',
        lbfgs_max_iter=20000,coordinates='pair-distances')
