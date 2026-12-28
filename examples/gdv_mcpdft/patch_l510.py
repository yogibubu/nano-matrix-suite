"""Connect converged native Davidson roots to the private MC energy path."""

from pathlib import Path
import sys

root = Path(sys.argv[1])
source = Path(sys.argv[2])
s = (source / "l510.F").read_text()
anchor = "      Call TStamp(1,'Bot of Davids.')"
if s.count(anchor) != 1:
    raise RuntimeError("Native Davidson completion anchor is not unique.")
s = s.replace(
    anchor,
    """      If(NEndFG.eq.1) then
        Call MCMDav(IFlg39,INum,NSec,Norb,NEAAct,NEBAct,NStriA,
     $    IBuVec,IBuNC,Core,NWord)
      EndIf
"""
    + anchor,
)
s += (root / "mcmexport.F").read_text()
(root / "build/l510.F").write_text(s)
