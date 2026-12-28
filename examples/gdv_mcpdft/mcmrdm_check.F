      Program MCRChk
      Implicit Real*8(A-H,O-Z)
      Common/IO/In,IOut,IPunch
      Dimension V(2000000)
      In=5
      IOut=6
      IPunch=7
      Read(In,*) M,NE,NS,NC
      Call MRTest(M,NE,NS,NC,V,2000000)
      End
*Deck MRTest
      Subroutine MRTest(M,NE,NS,NC,V,NW)
      Implicit Real*8(A-H,O-Z)
      Dimension V(NW)
C     Test native string maps and spin-resolved densities independently
C     of any integral evaluation or orbital optimization.
      ILst=1
      IIIZ=ILst+IntOWP(NS)
      IIE=IIIZ+IntOWP(NE*M)
      IMap=IIE+IntOWP(NE)
      ISign=IMap+IntOWP(M*M*NS)
      IC=ISign+IntOWP(M*M*NS)
      ICF=IC+NC
      IDM=ICF+NS*NS
      IAB=IDM+M*M
      IV=IAB+M**4
      If(IV.gt.NW) Stop 1
      Call BldIIZ(NE,M,V(IIIZ))
      Call GenLis(NE,M,NS,V(ILst),V(IIE),V(IIIZ))
      If(NC.eq.0) then
        Call MCRLst(NS,V(ILst))
        Return
      EndIf
      Read(5,*) (V(IC+I-1),I=1,NC)
      Call MCMRDM(M,NE,NS,NC,V(ILst),V(IIIZ),V(IC),V(IMap),
     $  V(ISign),V(ICF),V(IDM),V(IAB),D,S2)
      Write(6,1000) D,S2
      Write(6,1000) (V(IDM+I-1),I=1,M*M)
      Write(6,1000) (V(IAB+I-1),I=1,M**4)
 1000 Format(1P,3D26.17)
      End
*Deck MCRLst
      Subroutine MCRLst(N,Lst)
      Implicit Real*8(A-H,O-Z)
      Dimension Lst(N)
      Write(6,1000) (Lst(I),I=1,N)
 1000 Format(6I18)
      Return
      End
