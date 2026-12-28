"""Extend the private state-density L608 bridge to native translated r2SCAN.

Run patch_l608.py first in a separate private build. The qualified PBE path
remains mode 1; mode 2 uses the existing native r2SCAN quadrature kernel.
"""
from pathlib import Path
import sys

root = Path(sys.argv[1])
path = root / "build/l608.F"
s = path.read_text()


def replace(old, new):
    global s
    if s.count(old) != 1:
        raise RuntimeError(f"Native source anchor is not unique: {old[:80]}")
    s = s.replace(old, new)


# State-resolved density import is shared. Independent PBE components and
# the rational PBE model are evaluated exclusively in their original mode.
head, tail = s.split("*Deck PDFTW1", 1)
head = head.replace("IOp(299).eq.1", "IOp(299).ge.1")
head = head.replace("IOp(299).ne.1", "IOp(299).lt.1")
s = head + "*Deck PDFTW1" + tail
replace(
    "          If(IExCor(1).ne.IPBE.or.ITrPDF.ne.1)\n"
    "     $      Call GauErr('MATRIX MC requires translated PBE.')",
    """          If(IOp(299).eq.1.and.IExCor(1).ne.IPBE)
     $      Call GauErr('MATRIX MC requires PBE in mode 1.')
          If(IOp(299).eq.2.and.IExCor(1).ne.86072)
     $      Call GauErr('MATRIX MC requires r2SCAN in mode 2.')
          If(IOp(299).gt.2.or.ITrPDF.ne.1)
     $      Call GauErr('Unsupported MATRIX on-top mode.')""",
)
replace(
    "            If(IOp(299).ge.1) then\n              Chi=Min",
    "            If(IOp(299).eq.1) then\n              Chi=Min",
)
replace(
    "            EndIf\n 1201       Format(' MATRIX MC state=',I3,' D=',F18.13,",
    """            EndIf
            If(IOp(299).eq.2) then
              Write(IOut,1206) ISt,ENTVJ,V(IOff+IExc),ETot1
            EndIf
 1206       Format(' MATRIX tr2SCAN state=',I3,
     $        ' classical/ontop/total=',3F23.14)
 1201       Format(' MATRIX MC state=',I3,' D=',F18.13,""",
)
replace(
    "              Write(FGFile,1204) ISt\n 1204",
    """              Write(FGFile,1204) ISt
              If(IOp(299).eq.2) Write(FGFile,1205) ISt
 1205         Format('matrix_tr2_grid_',I3.3,'.bin')
 1204""",
)
replace(
    "      Call PDFT1w(ITran,NMO,NGrid,VarV(IVRA),VarV(IVRB),VarV(IVGA),",
    """C     A holds the full per-spin MC kinetic density; B initially holds
C     only the active density used to build the pair density. Save A/rho
C     before translation, then translate tau with the same spin factors.
      If(IntVec(6).eq.2) then
        If(IVTA.le.0.or.IVTB.le.0)
     $    Call GauErr('Missing kinetic density for translated r2SCAN.')
        Do 301 IG=1,NGrid
          Scr(IG,ID1PI)=0.0d0
          If(VarV(IVRA+IG-1).ge.0.5d-15)
     $      Scr(IG,ID1PI)=VarV(IVTA+IG-1)/VarV(IVRA+IG-1)
  301     Continue
      EndIf
      Call PDFT1w(ITran,NMO,NGrid,VarV(IVRA),VarV(IVRB),VarV(IVGA),""",
)
replace(
    "     $  Scr(1,IValIJ))\n      Call XCV2U",
    """     $  Scr(1,IValIJ))
      If(IntVec(6).eq.2) then
        Do 302 IG=1,NGrid
          VarV(IVTA+IG-1)=Scr(IG,ID1PI)*VarV(IVRA+IG-1)
          VarV(IVTB+IG-1)=Scr(IG,ID1PI)*VarV(IVRB+IG-1)
  302     Continue
      EndIf
      Call XCV2U""",
)
replace(
    "      WPVec(IExc) = WPVec(IExc) + SProd(NGrid,Weight,F)\n"
    "      If(IntVec(6).eq.1) then",
    """      WPVec(IExc) = WPVec(IExc) + SProd(NGrid,Weight,F)
C     Export the exact translated meta-GGA inputs for independent replay.
      If(IntVec(6).eq.2.and.IntVec(7).eq.1) then
        Call IndIDV(-1,1,IVLoc,0,NGrid,IVRA,IVGA,IVTA,IVLA,IVHA,
     $    IVJA,IVDA,IVPA)
        Call IndIDV(-2,1,IVLoc,0,NGrid,IVRB,IVGB,IVTB,IVLB,IVHB,
     $    IVJB,IVDB,IVPB)
        Write(92) NGrid
        Write(92) ((Grid(IG,K),IG=1,NGrid),K=1,3),
     $    (Weight(IG),IG=1,NGrid),
     $    (VarV(IVRA+IG-1),IG=1,NGrid),
     $    (VarV(IVRB+IG-1),IG=1,NGrid),
     $    ((VarV(IVGA+K*NGrid+IG-1),IG=1,NGrid),K=0,2),
     $    ((VarV(IVGB+K*NGrid+IG-1),IG=1,NGrid),K=0,2),
     $    (VarV(IVTA+IG-1),IG=1,NGrid),
     $    (VarV(IVTB+IG-1),IG=1,NGrid),(F(IG),IG=1,NGrid)
      EndIf
      If(IntVec(6).eq.1) then""",
)
path.write_text(s)
print(path)
