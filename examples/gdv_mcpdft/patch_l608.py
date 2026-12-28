"""Apply narrowly scoped changes to a private, staged GDV Link 608."""

from pathlib import Path
import sys

root = Path(sys.argv[1])
source = Path(sys.argv[2])
s = (source / "l608.F").read_text()


def replace(old, new):
    global s
    if s.count(old) != 1:
        raise RuntimeError(f"Native source anchor is not unique: {old[:80]}")
    s = s.replace(old, new)


replace("      Character*80 NamDen", "      Character*80 NamDen\n      Character*40 FGFile")
replace(
    "      Integer FilNum",
    "C     MC energy variables follow the native implicit typing convention.\n      Integer FilNum",
)
replace(
    "        IStPD = 0\n        NStPD = 0",
    """        IStPD = 0
        NStPD = 0
        If(IOp(299).eq.1) then
          IStPD = 1
          Call MCMNSt(NStPD)
          If(IExCor(1).ne.IPBE.or.ITrPDF.ne.1)
     $      Call GauErr('MATRIX MC requires translated PBE.')
          EndIf""",
)
replace("        IExpPA = IExc + 1", "        IExpPA = IExc + 4")
replace(
    "        Call IClear(NIntVc,IntVec)",
    """        Call IClear(NIntVc,IntVec)
        IntVec(6) = IOp(299)
        IntVec(7) = IOp(298)""",
)
replace(
    """            Call RdWrB(3,0)
            Call FileIO(2,-IOCA,NBasis*NBsUse,V(ICMO),0)""",
    """            Call RdWrB(3,0)
            If(IOp(299).eq.1) then
              If(NBsUse.ne.NBasis)
     $          Call GauErr('MATRIX MC requires full-rank AO basis.')
              Call MCRd(ISt,NBasis,NCore,NA,V(ICMO),V(IPA),
     $          V(IPB),V(IOff+IDMC2),ECas,Dens,EosMC,V(IV),MDV1)
            else
            Call FileIO(2,-IOCA,NBasis*NBsUse,V(ICMO),0)""",
)
replace(
    """            Call AMove(NTT,V(IPA),V(IPB))
            If(ITran.eq.ITrSt) then""",
    """            Call AMove(NTT,V(IPA),V(IPB))
            EndIf
            If(ITran.eq.ITrSt) then""",
)
replace("              ScaHFX(1) = -One", "              ScaHFX(1) = Zero")
replace(
    "     $          V(IPB),V(IOff+IDMC2),ECas,Dens,EosMC,V(IV),MDV1)\n            else",
    "     $          V(IPB),V(IOff+IDMC2),ECas,Dens,EosMC,V(IV),MDV1)\n              Call AMove(NTT,V(IPA),V(IPB))\n            else",
)
replace(
    "              ENTVJ = ETot(1) - Ex(1) - Ec(1) - E6(1)\n              endIf",
    "              ENTVJ = ETot(1) - Ex(1) - Ec(1) - E6(1)\n              endIf\n            If(IOp(299).eq.1) then\n              Call MCRd(ISt,NBasis,NCore,NA,V(ICMO),V(IPA),\n     $          V(IPB),V(IOff+IDMC2),ECas,Dens,EosMC,V(IV),MDV1)\n            EndIf",
)

# MCRd supplies the exact state active density and a fully weighted
# on-top pair tensor. Only the original path needs FulA2P and Raf4D.
replace(
    """            If(ISt.eq.0) then
C             Fetch""",
    """            If(IOp(299).ne.1) then
            If(ISt.eq.0) then
C             Fetch""",
)
replace(
    """C           Convert AO 1PDM and MOs from pure to Cartesian AOs.""",
    """            EndIf
C           Convert AO 1PDM and MOs from pure to Cartesian AOs.""",
)
replace(
    """            V(IOff+IExc) = Zero""",
    """            Call AClear(4,V(IOff+IExc))
            If(IOp(299).eq.1.and.IOp(298).eq.1) then
              Write(FGFile,1204) ISt
 1204         Format('matrix_mc_grid_',I3.3,'.bin')
              Open(Unit=92,File=FGFile,Form='Unformatted',
     $          Status='Unknown')
              Rewind 92
            EndIf""",
)
replace(
    """            ETot1 = ENTVJ + V(IOff+IExc)""",
    """            If(IOp(299).eq.1.and.IOp(298).eq.1) then
              EndFile 92
              Close(92)
            EndIf
            ETot1 = ENTVJ + V(IOff+IExc)
            If(IOp(299).eq.1) then
              Chi=Min(One,(Dens/(2.0d0/3.0d0))**6)
              Bmix=One/(5.0d0-2.0d0*Chi)
              EModel=ENTVJ+0.2d0*(ECas-ENTVJ)+
     $          0.8d0*V(IOff+IExc+1)+
     $          (One-0.2d0*Chi)*V(IOff+IExc+2)+
     $          (One-Bmix*Chi)*V(IOff+IExc+3)+
     $          (Bmix-0.2d0)*EosMC
C             Standard-PBE controls use the same explicitly normalized
C             PBE constants as the new functional. The original EPDFT
C             output below retains Gaussian's native PBE convention.
              ERef=ENTVJ+V(IOff+IExc+1)+V(IOff+IExc+2)+
     $          V(IOff+IExc+3)
              Write(IOut,1201) ISt,Dens,Chi,Bmix
              Write(IOut,1202) ENTVJ,V(IOff+IExc+1),
     $          V(IOff+IExc+2),V(IOff+IExc+3),EosMC
              Write(IOut,1203) ISt,ERef,
     $          0.25d0*ECas+0.75d0*ERef,EModel
            EndIf
 1201       Format(' MATRIX MC state=',I3,' D=',F18.13,
     $        ' chi=',F18.13,' b=',F18.13)
 1202       Format(' MATRIX MC classical/X/Css/Cos/Kos=',5F23.14)
 1203       Format(' MATRIX MC energies state=',I3,
     $        ' tPBE/tPBE0/ours=',3F23.14)""",
)
# Callback extension: integrate independent PBE spin-correlation components
# on exactly the native translated grid. Original PDFT energy is retained.
replace(
    """      WPVec(IExc) = WPVec(IExc) + SProd(NGrid,Weight,F)""",
    """      WPVec(IExc) = WPVec(IExc) + SProd(NGrid,Weight,F)
      If(IntVec(6).eq.1) then
        Call IndIDV(-1,1,IVLoc,0,NGrid,IVRA,IVGA,IVTA,IVLA,IVHA,
     $    IVJA,IVDA,IVPA)
        Call IndIDV(-2,1,IVLoc,0,NGrid,IVRB,IVGB,IVTB,IVLB,IVHB,
     $    IVJB,IVDB,IVPB)
        Do 10 IG=1,NGrid
          GA=0.0d0
          GB=0.0d0
          GC=0.0d0
          Do 5 K=0,2
            DA=VarV(IVGA+K*NGrid+IG-1)
            DB=VarV(IVGB+K*NGrid+IG-1)
            GA=GA+DA*DA
            GB=GB+DB*DB
            GC=GC+DA*DB
    5       Continue
          Call MCMXC(VarV(IVRA+IG-1),VarV(IVRB+IG-1),
     $      GA,GB,GC,EX,EC,CS)
          Scr(IG,1)=EX
          Scr(IG,2)=EC
          Scr(IG,3)=CS
          WPVec(IExc+1)=WPVec(IExc+1)+Weight(IG)*EX
          WPVec(IExc+2)=WPVec(IExc+2)+Weight(IG)*CS
          WPVec(IExc+3)=WPVec(IExc+3)+Weight(IG)*(EC-CS)
   10     Continue
        If(IntVec(7).eq.1) then
          Write(92) NGrid
          Write(92) ((Grid(IG,K),IG=1,NGrid),K=1,3),
     $      (Weight(IG),IG=1,NGrid),
     $      (VarV(IVRA+IG-1),IG=1,NGrid),
     $      (VarV(IVRB+IG-1),IG=1,NGrid),
     $      ((VarV(IVGA+K*NGrid+IG-1),IG=1,NGrid),K=0,2),
     $      ((VarV(IVGB+K*NGrid+IG-1),IG=1,NGrid),K=0,2),
     $      ((Scr(IG,K),IG=1,NGrid),K=1,3)
        EndIf
      EndIf""",
)
s += (root / "mcrd.F").read_text()
(root / "build/l608.F").write_text(s)
