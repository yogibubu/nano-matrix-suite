C MATRIX GICForge local-equivalence helpers.
C Strict Fortran77-compatible kernels used to align the Fortran path with
C Python SMITH local stretch/angle SALC classification.
C
C These routines do not build final GIC rows.  They classify local primitives
C before the existing local SVD/Jacobi machinery is called.

      Subroutine ORCLBND(NBOND,IAT,JAT,C,ZEFF,CLASS,NCLASS)
      Implicit Real*8(A-H,O-Z)
      Integer NBOND,IAT(*),JAT(*),CLASS(*),NCLASS
      Dimension C(3,*),ZEFF(*)
      Dimension K1(200),K2(200),KD(200)
      Data TZ/5.0D-4/,TD/1.0D-3/

      NCLASS=0
      Do 100 I=1,NBOND
       Z1=ZEFF(IAT(I))
       Z2=ZEFF(JAT(I))
       If(Z1.gt.Z2) then
        TMP=Z1
        Z1=Z2
        Z2=TMP
       EndIf
       D=DSQRT((C(1,IAT(I))-C(1,JAT(I)))**2+
     $         (C(2,IAT(I))-C(2,JAT(I)))**2+
     $         (C(3,IAT(I))-C(3,JAT(I)))**2)
       CLASS(I)=0
       Do 20 K=1,NCLASS
        If(DABS(Z1-DBLE(K1(K))*TZ).le.TZ.and.
     $     DABS(Z2-DBLE(K2(K))*TZ).le.TZ.and.
     $     DABS(D-DBLE(KD(K))*TD).le.TD) then
         CLASS(I)=K
         Goto 30
        EndIf
   20  Continue
   30  Continue
       If(CLASS(I).eq.0) then
        NCLASS=NCLASS+1
        CLASS(I)=NCLASS
        K1(NCLASS)=NINT(Z1/TZ)
        K2(NCLASS)=NINT(Z2/TZ)
        KD(NCLASS)=NINT(D/TD)
       EndIf
  100 Continue
      Return
      End

      Subroutine ORCLLIG(CENTER,NNEI,NEI,C,ZEFF,CLASS,NCLASS)
      Implicit Real*8(A-H,O-Z)
      Integer CENTER,NNEI,NEI(*),CLASS(*),NCLASS
      Dimension C(3,*),ZEFF(*)
      Dimension KZ(NNEI),KD(NNEI)
      Data TZ/5.0D-4/,TD/1.0D-3/

      NCLASS=0
      Do 100 I=1,NNEI
       IA=NEI(I)
       D=DSQRT((C(1,IA)-C(1,CENTER))**2+
     $         (C(2,IA)-C(2,CENTER))**2+
     $         (C(3,IA)-C(3,CENTER))**2)
       CLASS(I)=0
       Do 20 K=1,NCLASS
        If(DABS(ZEFF(IA)-DBLE(KZ(K))*TZ).le.TZ.and.
     $     DABS(D-DBLE(KD(K))*TD).le.TD) then
         CLASS(I)=K
         Goto 30
        EndIf
   20  Continue
   30  Continue
       If(CLASS(I).eq.0) then
        NCLASS=NCLASS+1
        CLASS(I)=NCLASS
        KZ(NCLASS)=NINT(ZEFF(IA)/TZ)
        KD(NCLASS)=NINT(D/TD)
       EndIf
  100 Continue
      Return
      End

      Subroutine ORCLTPL(CENTER,NNEI,NEI,C,ITPL,SCORE)
C     Backward-compatible template recognizer entry point.
      Implicit Real*8(A-H,O-Z)
      Integer CENTER,NNEI,NEI(*),ITPL,IAMB
      Dimension C(3,*)
      Real*8 MARGIN
      Call ORCLTPLX(CENTER,NNEI,NEI,C,ITPL,SCORE,MARGIN,IAMB)
      Return
      End

      Subroutine ORCLTPLX(CENTER,NNEI,NEI,C,ITPL,SCORE,MARGIN,IAMB)
      Implicit Real*8(A-H,O-Z)
      Integer CENTER,NNEI,NEI(*),ITPL,IAMB
      Real*8 MARGIN
      Dimension C(3,*),A(105),T(105)

      ITPL=0
      IAMB=0
      SCORE=1.0D30
      SECOND=1.0D30
      MARGIN=1.0D30
      If(NNEI.lt.4.or.NNEI.gt.14) Return
      Call ORCLCOS(CENTER,NNEI,NEI,C,A)
      NTP=2
      If(NNEI.eq.12) NTP=4
      If(NNEI.ge.13) NTP=1
      Do 100 JTPL=1,NTP
       Call ORCLTCOS(NNEI,JTPL,T,NT)
       If(NT.ne.NNEI*(NNEI-1)/2) Goto 100
       S=0.0D0
       Do 20 I=1,NT
        S=S+(A(I)-T(I))**2
   20  Continue
       S=DSQRT(S/DBLE(NT))
       If(S.lt.SCORE) then
        SECOND=SCORE
        SCORE=S
        ITPL=JTPL
       ElseIf(S.lt.SECOND) then
        SECOND=S
       EndIf
  100 Continue
      MARGIN=SECOND-SCORE
      THRESH=1.2D-1
      If(NNEI.ge.10) THRESH=8.0D-2
      If(SCORE.gt.THRESH) then
       ITPL=0
      ElseIf(NNEI.lt.10.and.MARGIN.lt.2.0D-2.and.
     $ SCORE.gt.DMAX1(1.0D-12,0.25D0*MARGIN)) then
       ITPL=0
       IAMB=1
      EndIf
      Return
      End

      Subroutine ORCLCOS(CENTER,NNEI,NEI,C,A)
      Implicit Real*8(A-H,O-Z)
      Integer CENTER,NNEI,NEI(*)
      Dimension C(3,*),A(*),V(3,NNEI)
      K=0
      Do 20 I=1,NNEI
       IA=NEI(I)
       RN=0.0D0
       Do 10 M=1,3
        V(M,I)=C(M,IA)-C(M,CENTER)
        RN=RN+V(M,I)**2
   10  Continue
       RN=DSQRT(RN)
       If(RN.gt.0.0D0) then
        Do 15 M=1,3
         V(M,I)=V(M,I)/RN
   15   Continue
       EndIf
   20 Continue
      Do 40 I=1,NNEI-1
       Do 30 J=I+1,NNEI
        K=K+1
        A(K)=V(1,I)*V(1,J)+V(2,I)*V(2,J)+V(3,I)*V(3,J)
   30  Continue
   40 Continue
      Call ORCLSORT(K,A)
      Return
      End

      Subroutine ORCLACL(NNEI,ITPL,VALUE,ICLASS)
C     Nearest ideal pair-cosine class for a recognized local template.
      Implicit Real*8(A-H,O-Z)
      Integer NNEI,ITPL,ICLASS
      Dimension T(105),CLS(105)
      Call ORCLTCLS(NNEI,ITPL,CLS,NC)
      ICLASS=0
      BEST=1.0D30
      Do 30 I=1,NC
       D=DABS(VALUE-CLS(I))
       If(D.lt.BEST) then
        BEST=D
        ICLASS=I
       EndIf
   30 Continue
      Return
      End

      Subroutine ORCLTCLS(NNEI,ITPL,CLS,NC)
C     Ordered ideal pair-cosine classes for one frozen template.
      Implicit Real*8(A-H,O-Z)
      Integer NNEI,ITPL,NC
      Dimension T(105),CLS(105)
      Call ORCLTCOS(NNEI,ITPL,T,NT)
      NC=0
      Do 20 I=1,NT
       If(NC.eq.0.or.DABS(T(I)-CLS(NC)).gt.2.0D-2) then
        NC=NC+1
        CLS(NC)=T(I)
       Else
        CLS(NC)=0.5D0*(CLS(NC)+T(I))
       EndIf
   20 Continue
      Return
      End

      Subroutine ORCLMAP(CENTER,NNEI,NEI,C,ITPL,MAP,OK)
C     Edge-colored graph assignment from ideal slots to actual ligands.
      Implicit Real*8(A-H,O-Z)
      Parameter(MXNEI=20)
      Integer CENTER,NNEI,NEI(*),ITPL,MAP(*),OK
      Integer TC(MXNEI,MXNEI),AC(MXNEI,MXNEI),USED(MXNEI)
      Dimension C(3,*),TV(3,MXNEI),AV(3,MXNEI)
      Call ORCLTVEC(NNEI,ITPL,TV,NV)
      OK=0
      If(NV.ne.NNEI.or.NNEI.gt.MXNEI) Return
      Do 30 I=1,NNEI
       RN=0.0D0
       USED(I)=0
       MAP(I)=0
       TC(I,I)=-1
       AC(I,I)=-1
       Do 10 K=1,3
        AV(K,I)=C(K,NEI(I))-C(K,CENTER)
        RN=RN+AV(K,I)*AV(K,I)
   10  Continue
       RN=DSQRT(RN)
       If(RN.le.1.0D-12) Return
       Do 20 K=1,3
        AV(K,I)=AV(K,I)/RN
   20  Continue
   30 Continue
      Do 50 I=1,NNEI-1
       Do 40 J=I+1,NNEI
        TDOT=TV(1,I)*TV(1,J)+TV(2,I)*TV(2,J)+TV(3,I)*TV(3,J)
        ADOT=AV(1,I)*AV(1,J)+AV(2,I)*AV(2,J)+AV(3,I)*AV(3,J)
        Call ORCLACL(NNEI,ITPL,TDOT,TC(I,J))
        Call ORCLACL(NNEI,ITPL,ADOT,AC(I,J))
        TC(J,I)=TC(I,J)
        AC(J,I)=AC(I,J)
   40  Continue
   50 Continue
      Call ORCLBT(NNEI,1,TC,AC,MAP,USED,OK)
      Return
      End

      Recursive Subroutine ORCLBT(N,SLOT,TC,AC,MAP,USED,OK)
      Implicit None
      Integer N,SLOT,TC(20,20),AC(20,20),MAP(*),USED(*),OK
      Integer Candidate,Previous,Compatible
      If(SLOT.gt.N) then
       OK=1
       Return
      EndIf
      Do 30 Candidate=1,N
       If(USED(Candidate).ne.0) GoTo 30
       Compatible=1
       Do 10 Previous=1,SLOT-1
        If(TC(SLOT,Previous).ne.AC(Candidate,MAP(Previous)))
     $   Compatible=0
   10  Continue
       If(Compatible.eq.0) GoTo 30
       MAP(SLOT)=Candidate
       USED(Candidate)=1
       Call ORCLBT(N,SLOT+1,TC,AC,MAP,USED,OK)
       If(OK.eq.1) Return
       USED(Candidate)=0
       MAP(SLOT)=0
   30 Continue
      Return
      End

      Subroutine ORCLCATG(NMAX,CENTER,NNEI,NEI,C,ITPL,NPRIM,LAT1,
     $ LAT2,G,IOK)
C     Fixed ideal-template angular Gram operator in actual ligand order.
C
C     Actual cosines are used only to assign each ligand pair to the nearest
C     frozen template class.  The Wilson-row metric itself is then evaluated
C     from ideal class values at unit radius.  Its nonzero eigenvectors are
C     therefore catalog SALCs, independent of molecular distortions.
      Implicit Real*8(A-H,O-Z)
      Parameter(MXNEI=20,MXPRM=496)
      Integer NMAX,CENTER,NNEI,NEI(*),ITPL,NPRIM,LAT1(*),LAT2(*)
      Integer IOK,Map(MXNEI),Inv(MXNEI)
      Dimension C(3,*),G(NMAX,*),DMat(MXNEI,MXNEI)
      Dimension TV(3,MXNEI),W(MXNEI,MXNEI,MXPRM)

      IOK=0
      If(NNEI.gt.MXNEI.or.NPRIM.gt.MXPRM) Return
      Call ORCLTVEC(NNEI,ITPL,TV,NV)
      If(NV.ne.NNEI) Return
      Call ORCLMAP(CENTER,NNEI,NEI,C,ITPL,Map,IOK)
      If(IOK.eq.0) Return
      Do 45 I=1,NNEI
       Inv(Map(I))=I
       DMat(I,I)=1.0D0
   45 Continue
      Do 60 I=1,NNEI-1
       Do 50 J=I+1,NNEI
        IS=Inv(I)
        JS=Inv(J)
        DMat(I,J)=TV(1,IS)*TV(1,JS)+TV(2,IS)*TV(2,JS)+
     $   TV(3,IS)*TV(3,JS)
        DMat(J,I)=DMat(I,J)
   50  Continue
   60 Continue

      Do 100 IP=1,NPRIM
       Do 90 IA=1,NNEI+1
        Do 80 K=1,NNEI
         W(IA,K,IP)=0.0D0
   80   Continue
   90  Continue
       IS=0
       JS=0
       Do 95 K=1,NNEI
        If(NEI(K).eq.LAT1(IP)) IS=K
        If(NEI(K).eq.LAT2(IP)) JS=K
   95  Continue
       COSA=DMat(IS,JS)
       SINA=DSQRT(DMAX1(1.0D-20,1.0D0-COSA*COSA))
       W(IS+1,IS,IP)=COSA/SINA
       W(IS+1,JS,IP)=-1.0D0/SINA
       W(JS+1,JS,IP)=COSA/SINA
       W(JS+1,IS,IP)=-1.0D0/SINA
       W(1,IS,IP)=(1.0D0-COSA)/SINA
       W(1,JS,IP)=(1.0D0-COSA)/SINA
  100 Continue

      Do 150 IP=1,NPRIM
       Do 140 JP=1,NPRIM
        SUM=0.0D0
        Do 130 IA=1,NNEI+1
         Do 120 I=1,NNEI
          Do 110 J=1,NNEI
           SUM=SUM+W(IA,I,IP)*DMat(I,J)*W(IA,J,JP)
  110     Continue
  120    Continue
  130   Continue
        G(IP,JP)=SUM
  140  Continue
  150 Continue
      Return
      End

      Subroutine ORCLTVEC(NNEI,JTPL,V,N)
      Implicit Real*8(A-H,O-Z)
      Integer NNEI,JTPL,N
      Dimension V(3,*)
      N=0
      If(NNEI.eq.4.and.JTPL.eq.1) then
C      tetrahedral
       R3=1.0D0/DSQRT(3.0D0)
       Call ORCLSET(V,1,R3,R3,R3)
       Call ORCLSET(V,2,R3,-R3,-R3)
       Call ORCLSET(V,3,-R3,R3,-R3)
       Call ORCLSET(V,4,-R3,-R3,R3)
      ElseIf(NNEI.eq.4.and.JTPL.eq.2) then
C      square planar
       Call ORCLSET(V,1,1.0D0,0.0D0,0.0D0)
       Call ORCLSET(V,2,-1.0D0,0.0D0,0.0D0)
       Call ORCLSET(V,3,0.0D0,1.0D0,0.0D0)
       Call ORCLSET(V,4,0.0D0,-1.0D0,0.0D0)
      ElseIf(NNEI.eq.5.and.JTPL.eq.1) then
C      trigonal bipyramidal
       Call ORCLPOL(3,0.0D0,0.0D0,V)
       V(1,4)=0.0D0
       V(2,4)=0.0D0
       V(3,4)=1.0D0
       V(1,5)=0.0D0
       V(2,5)=0.0D0
       V(3,5)=-1.0D0
      ElseIf(NNEI.eq.5.and.JTPL.eq.2) then
C      square pyramidal
       Call ORCLPOL(4,-0.35D0,0.7853981633974483D0,V)
       Call ORCLSET(V,5,0.0D0,0.0D0,1.0D0)
      ElseIf(NNEI.eq.6.and.JTPL.eq.1) then
C      octahedral
       Call ORCLSET(V,1, 1.0D0, 0.0D0, 0.0D0)
       Call ORCLSET(V,2,-1.0D0, 0.0D0, 0.0D0)
       Call ORCLSET(V,3, 0.0D0, 1.0D0, 0.0D0)
       Call ORCLSET(V,4, 0.0D0,-1.0D0, 0.0D0)
       Call ORCLSET(V,5, 0.0D0, 0.0D0, 1.0D0)
       Call ORCLSET(V,6, 0.0D0, 0.0D0,-1.0D0)
      ElseIf(NNEI.eq.6.and.JTPL.eq.2) then
C      trigonal prismatic
       Call ORCLPOL(3,0.55D0,0.0D0,V)
       Call ORCLPOL2(3,-0.55D0,0.0D0,V,4)
      ElseIf(NNEI.eq.7.and.JTPL.eq.1) then
C      pentagonal bipyramidal
       Call ORCLPOL(5,0.0D0,0.0D0,V)
       Call ORCLSET(V,6,0.0D0,0.0D0,1.0D0)
       Call ORCLSET(V,7,0.0D0,0.0D0,-1.0D0)
      ElseIf(NNEI.eq.7.and.JTPL.eq.2) then
C      capped octahedral
       Call ORCLSET(V,1, 1.0D0, 0.0D0, 0.0D0)
       Call ORCLSET(V,2,-1.0D0, 0.0D0, 0.0D0)
       Call ORCLSET(V,3, 0.0D0, 1.0D0, 0.0D0)
       Call ORCLSET(V,4, 0.0D0,-1.0D0, 0.0D0)
       Call ORCLSET(V,5, 0.0D0, 0.0D0, 1.0D0)
       Call ORCLSET(V,6, 0.0D0, 0.0D0,-1.0D0)
       R3=1.0D0/DSQRT(3.0D0)
       Call ORCLSET(V,7,R3,R3,R3)
      ElseIf(NNEI.eq.8.and.JTPL.eq.1) then
C      square antiprismatic
       Call ORCLPOL(4,0.45D0,0.0D0,V)
       Call ORCLPOL2(4,-0.45D0,0.7853981633974483D0,V,5)
      ElseIf(NNEI.eq.8.and.JTPL.eq.2) then
C      dodecahedral-like (normalized cube-corner reference)
       R3=1.0D0/DSQRT(3.0D0)
       Call ORCLSET(V,1, R3, R3, R3)
       Call ORCLSET(V,2, R3, R3,-R3)
       Call ORCLSET(V,3, R3,-R3, R3)
       Call ORCLSET(V,4, R3,-R3,-R3)
       Call ORCLSET(V,5,-R3, R3, R3)
       Call ORCLSET(V,6,-R3, R3,-R3)
       Call ORCLSET(V,7,-R3,-R3, R3)
       Call ORCLSET(V,8,-R3,-R3,-R3)
      ElseIf(NNEI.eq.9.and.JTPL.eq.1) then
C      tricapped trigonal prism
       Call ORCLPOL(3,0.58D0,0.0D0,V)
       Call ORCLPOL2(3,-0.58D0,0.0D0,V,4)
       Call ORCLPOL2(3,0.0D0,1.0471975511965977D0,V,7)
      ElseIf(NNEI.eq.9.and.JTPL.eq.2) then
C      capped square antiprismatic
       Call ORCLPOL(4,0.42D0,0.0D0,V)
       Call ORCLPOL2(4,-0.42D0,0.7853981633974483D0,V,5)
       Call ORCLSET(V,9,0.0D0,0.0D0,1.0D0)
      ElseIf(NNEI.eq.10.and.JTPL.eq.1) then
C      bicapped square antiprismatic
       Call ORCLPOL(4,0.45D0,0.0D0,V)
       Call ORCLPOL2(4,-0.45D0,0.7853981633974483D0,V,5)
       Call ORCLSET(V,9,0.0D0,0.0D0,1.0D0)
       Call ORCLSET(V,10,0.0D0,0.0D0,-1.0D0)
      ElseIf(NNEI.eq.10.and.JTPL.eq.2) then
C      bicapped dodecahedral reference
       PHI=1.618033988749895D0
       R=DSQRT(1.0D0+PHI*PHI)
       Call ORCLSET(V,1,0.0D0,1.0D0/R,PHI/R)
       Call ORCLSET(V,2,0.0D0,-1.0D0/R,PHI/R)
       Call ORCLSET(V,3,0.0D0,1.0D0/R,-PHI/R)
       Call ORCLSET(V,4,0.0D0,-1.0D0/R,-PHI/R)
       Call ORCLSET(V,5,1.0D0/R,PHI/R,0.0D0)
       Call ORCLSET(V,6,-1.0D0/R,PHI/R,0.0D0)
       Call ORCLSET(V,7,1.0D0/R,-PHI/R,0.0D0)
       Call ORCLSET(V,8,-1.0D0/R,-PHI/R,0.0D0)
       Call ORCLSET(V,9,0.0D0,0.0D0,1.0D0)
       Call ORCLSET(V,10,0.0D0,0.0D0,-1.0D0)
      ElseIf(NNEI.eq.11.and.JTPL.eq.1) then
C      capped icosahedral
       PHI=1.618033988749895D0
       R=DSQRT(1.0D0+PHI*PHI)
       Call ORCLSET(V,1,0.0D0,1.0D0/R,PHI/R)
       Call ORCLSET(V,2,0.0D0,-1.0D0/R,PHI/R)
       Call ORCLSET(V,3,0.0D0,1.0D0/R,-PHI/R)
       Call ORCLSET(V,4,0.0D0,-1.0D0/R,-PHI/R)
       Call ORCLSET(V,5,1.0D0/R,PHI/R,0.0D0)
       Call ORCLSET(V,6,-1.0D0/R,PHI/R,0.0D0)
       Call ORCLSET(V,7,1.0D0/R,-PHI/R,0.0D0)
       Call ORCLSET(V,8,-1.0D0/R,-PHI/R,0.0D0)
       Call ORCLSET(V,9,PHI/R,0.0D0,1.0D0/R)
       Call ORCLSET(V,10,PHI/R,0.0D0,-1.0D0/R)
       Call ORCLSET(V,11,-PHI/R,0.0D0,1.0D0/R)
      ElseIf(NNEI.eq.11.and.JTPL.eq.2) then
C      octadecahedral reference
       Call ORCLPOL(5,0.45D0,0.0D0,V)
       Call ORCLPOL2(5,-0.45D0,0.6283185307179586D0,V,6)
       Call ORCLSET(V,11,0.0D0,0.0D0,1.0D0)
      ElseIf(NNEI.eq.12.and.JTPL.eq.1) then
C      icosahedral
       PHI=1.618033988749895D0
       R=DSQRT(1.0D0+PHI*PHI)
       Call ORCLSET(V,1,0.0D0,1.0D0/R,PHI/R)
       Call ORCLSET(V,2,0.0D0,-1.0D0/R,PHI/R)
       Call ORCLSET(V,3,0.0D0,1.0D0/R,-PHI/R)
       Call ORCLSET(V,4,0.0D0,-1.0D0/R,-PHI/R)
       Call ORCLSET(V,5,1.0D0/R,PHI/R,0.0D0)
       Call ORCLSET(V,6,-1.0D0/R,PHI/R,0.0D0)
       Call ORCLSET(V,7,1.0D0/R,-PHI/R,0.0D0)
       Call ORCLSET(V,8,-1.0D0/R,-PHI/R,0.0D0)
       Call ORCLSET(V,9,PHI/R,0.0D0,1.0D0/R)
       Call ORCLSET(V,10,PHI/R,0.0D0,-1.0D0/R)
       Call ORCLSET(V,11,-PHI/R,0.0D0,1.0D0/R)
       Call ORCLSET(V,12,-PHI/R,0.0D0,-1.0D0/R)
      ElseIf(NNEI.eq.12.and.JTPL.eq.2) then
C      cuboctahedral
       R=1.0D0/DSQRT(2.0D0)
       Call ORCLSET(V,1,R,R,0.0D0)
       Call ORCLSET(V,2,R,-R,0.0D0)
       Call ORCLSET(V,3,-R,R,0.0D0)
       Call ORCLSET(V,4,-R,-R,0.0D0)
       Call ORCLSET(V,5,R,0.0D0,R)
       Call ORCLSET(V,6,R,0.0D0,-R)
       Call ORCLSET(V,7,-R,0.0D0,R)
       Call ORCLSET(V,8,-R,0.0D0,-R)
       Call ORCLSET(V,9,0.0D0,R,R)
       Call ORCLSET(V,10,0.0D0,R,-R)
       Call ORCLSET(V,11,0.0D0,-R,R)
       Call ORCLSET(V,12,0.0D0,-R,-R)
      ElseIf(NNEI.eq.12.and.JTPL.eq.3) then
C      hexagonal bipyramidal reference
       Call ORCLPOL(6,0.5D0,0.0D0,V)
       Call ORCLPOL2(6,-0.5D0,0.0D0,V,7)
      ElseIf(NNEI.eq.12.and.JTPL.eq.4) then
C      anticuboctahedral (hexagonal ring with staggered triangular caps)
       Call ORCLPOL(6,0.0D0,0.0D0,V)
       Call ORCLPOL2(3,0.7D0,0.5235987755982988D0,V,7)
       Call ORCLPOL2(3,-0.7D0,0.5235987755982988D0,V,10)
      ElseIf(NNEI.eq.13.and.JTPL.eq.1) then
C      capped cuboctahedral
       R=1.0D0/DSQRT(2.0D0)
       Call ORCLSET(V,1,R,R,0.0D0)
       Call ORCLSET(V,2,R,-R,0.0D0)
       Call ORCLSET(V,3,-R,R,0.0D0)
       Call ORCLSET(V,4,-R,-R,0.0D0)
       Call ORCLSET(V,5,R,0.0D0,R)
       Call ORCLSET(V,6,R,0.0D0,-R)
       Call ORCLSET(V,7,-R,0.0D0,R)
       Call ORCLSET(V,8,-R,0.0D0,-R)
       Call ORCLSET(V,9,0.0D0,R,R)
       Call ORCLSET(V,10,0.0D0,R,-R)
       Call ORCLSET(V,11,0.0D0,-R,R)
       Call ORCLSET(V,12,0.0D0,-R,-R)
       Call ORCLSET(V,13,0.0D0,0.0D0,1.0D0)
      ElseIf(NNEI.eq.14.and.JTPL.eq.1) then
C      bicapped hexagonal antiprismatic
       Call ORCLPOL(6,0.45D0,0.0D0,V)
       Call ORCLPOL2(6,-0.45D0,0.5235987755982988D0,V,7)
       Call ORCLSET(V,13,0.0D0,0.0D0,1.0D0)
       Call ORCLSET(V,14,0.0D0,0.0D0,-1.0D0)
      Else
       Return
      EndIf
      N=NNEI
      Return
      End

      Subroutine ORCLTCOS(NNEI,JTPL,A,N)
      Implicit Real*8(A-H,O-Z)
      Integer NNEI,JTPL,N
      Dimension A(*),V(3,20)
      Call ORCLTVEC(NNEI,JTPL,V,NV)
      If(NV.ne.NNEI) then
       N=0
       Return
      EndIf
      K=0
      Do 40 I=1,NNEI-1
       Do 30 J=I+1,NNEI
        K=K+1
        A(K)=V(1,I)*V(1,J)+V(2,I)*V(2,J)+V(3,I)*V(3,J)
   30  Continue
   40 Continue
      N=K
      Call ORCLSORT(N,A)
      Return
      End

      Subroutine ORCLSET(V,I,X,Y,Z)
      Implicit Real*8(A-H,O-Z)
      Dimension V(3,*)
      V(1,I)=X
      V(2,I)=Y
      V(3,I)=Z
      Return
      End

      Subroutine ORCLPOL(N,Z,PHASE,V)
      Implicit Real*8(A-H,O-Z)
      Dimension V(3,*)
      Call ORCLPOL2(N,Z,PHASE,V,1)
      Return
      End

      Subroutine ORCLPOL2(N,Z,PHASE,V,IOFF)
      Implicit Real*8(A-H,O-Z)
      Dimension V(3,*)
      PI=DACOS(-1.0D0)
      R=DSQRT(DMAX1(0.0D0,1.0D0-Z*Z))
      Do 10 I=1,N
       T=PHASE+2.0D0*PI*DBLE(I-1)/DBLE(N)
       V(1,IOFF+I-1)=R*DCOS(T)
       V(2,IOFF+I-1)=R*DSIN(T)
       V(3,IOFF+I-1)=Z
   10 Continue
      Return
      End

      Subroutine ORCLSORT(N,A)
      Implicit Real*8(A-H,O-Z)
      Dimension A(*)
      Do 20 I=1,N-1
       IM=I
       Do 10 J=I+1,N
        If(A(J).lt.A(IM)) IM=J
   10  Continue
       If(IM.ne.I) then
        T=A(I)
        A(I)=A(IM)
        A(IM)=T
       EndIf
   20 Continue
      Return
      End

      Subroutine ORCLSALC(NMax,N,Coef)
C     Canonical local SALCs: normalized A1 followed by Helmert contrasts.
C     The construction depends only on the frozen primitive order and is
C     therefore identical across compilers and Cartesian orientations.
      Implicit Real*8(A-H,O-Z)
      Integer NMax,N
      Dimension Coef(NMax,*)
      Do 20 I=1,N
       Do 10 J=1,N
        Coef(I,J)=0.0D0
   10  Continue
   20 Continue
      If(N.le.0) Return
      FAC=1.0D0/DSQRT(DBLE(N))
      Do 30 J=1,N
       Coef(J,1)=FAC
   30 Continue
      Do 60 IM=2,N
       M=IM-1
       DEN=DSQRT(DBLE(M*(M+1)))
       Do 40 J=1,M
        Coef(J,IM)=1.0D0/DEN
   40  Continue
       Coef(IM,IM)=-DBLE(M)/DEN
   60 Continue
      Return
      End

      Subroutine ORCLRING(N,Atoms,C,ZEFF,NRot,NRef)
C     Color-preserving subgroup of D(N), using Zeff and edge-length colors.
      Implicit Real*8(A-H,O-Z)
      Integer N,Atoms(*),NRot,NRef
      Integer OK
      Dimension C(3,*),ZEFF(*)
      Dimension KZ(20),KD(20)
      Data TZ/5.0D-4/,TD/1.0D-3/
      NRot=0
      NRef=0
      If(N.le.0.or.N.gt.20) Return
      Do 10 I=1,N
       J=I+1
       If(J.gt.N) J=1
       IA=Atoms(I)
       JA=Atoms(J)
       D=DSQRT((C(1,IA)-C(1,JA))**2+
     $         (C(2,IA)-C(2,JA))**2+
     $         (C(3,IA)-C(3,JA))**2)
       KZ(I)=NINT(ZEFF(IA)/TZ)
       KD(I)=NINT(D/TD)
   10 Continue
      Do 40 IS=0,N-1
       OK=1
       Do 30 I=1,N
        J=MOD(I-1+IS,N)+1
        If(KZ(I).ne.KZ(J).or.KD(I).ne.KD(J)) OK=0
   30  Continue
       If(OK.eq.1) NRot=NRot+1
   40 Continue
      Do 70 IS=0,N-1
       OK=1
       Do 60 I=1,N
        J=MOD(IS-(I-1)+10*N,N)+1
        If(KZ(I).ne.KZ(J).or.KD(I).ne.KD(J)) OK=0
   60  Continue
       If(OK.eq.1) NRef=NRef+1
   70 Continue
      Return
      End

      Subroutine ORCLGRP(CENTER,NNEI,NEI,C,CLASS,NCLASS,GROUP,CONF)
C     Human-readable local pseudogroup, never promoted to molecular symmetry.
      Implicit Real*8(A-H,O-Z)
      Integer CENTER,NNEI,NEI(*),CLASS(*),NCLASS
      Integer Count(NNEI)
      Real*8 Margin
      Dimension C(3,*),V(3,NNEI)
      Character*8 GROUP,CONF
      Do 5 I=1,NNEI
       Count(I)=0
    5 Continue
      MaxC=0
      NPair=0
      Do 10 I=1,NNEI
       Count(CLASS(I))=Count(CLASS(I))+1
       If(Count(CLASS(I)).gt.MaxC) MaxC=Count(CLASS(I))
       IA=NEI(I)
       RN=0.0D0
       Do 8 K=1,3
        V(K,I)=C(K,IA)-C(K,CENTER)
        RN=RN+V(K,I)**2
    8  Continue
       RN=DSQRT(RN)
       If(RN.gt.0.0D0) then
        Do 9 K=1,3
         V(K,I)=V(K,I)/RN
    9   Continue
       EndIf
   10 Continue
      GROUP='C1'
      CONF='HIGH'
      If(NNEI.eq.2.and.MaxC.eq.2) then
       GROUP='C2v'
      ElseIf(NNEI.eq.3.and.MaxC.eq.3) then
       Det=V(1,1)*(V(2,2)*V(3,3)-V(3,2)*V(2,3))-
     $     V(2,1)*(V(1,2)*V(3,3)-V(3,2)*V(1,3))+
     $     V(3,1)*(V(1,2)*V(2,3)-V(2,2)*V(1,3))
       If(DABS(Det).le.8.0D-2) then
        GROUP='D3h'
       Else
        GROUP='C3v'
       EndIf
      ElseIf(NNEI.eq.4.and.MaxC.eq.4) then
       Err=0.0D0
       Do 30 I=1,3
        Do 20 J=I+1,4
         Dot=V(1,I)*V(1,J)+V(2,I)*V(2,J)+V(3,I)*V(3,J)
         Err=Err+(Dot+1.0D0/3.0D0)**2
         NPair=NPair+1
   20   Continue
   30  Continue
       Err=DSQRT(Err/DBLE(NPair))
       If(Err.le.1.2D-1) then
        GROUP='Td'
       Else
        GROUP='D4h'
        CONF='MEDIUM'
       EndIf
      ElseIf(NNEI.ge.5.and.NNEI.le.14.and.MaxC.eq.NNEI) then
       Call ORCLTPLX(CENTER,NNEI,NEI,C,ITpl,Score,Margin,IAmb)
       If(ITpl.gt.0) then
        If(NNEI.eq.5.and.ITpl.eq.1) GROUP='D3h'
        If(NNEI.eq.5.and.ITpl.eq.2) GROUP='C4v'
        If(NNEI.eq.6.and.ITpl.eq.1) GROUP='Oh'
        If(NNEI.eq.6.and.ITpl.eq.2) GROUP='D3h'
        If(NNEI.eq.7.and.ITpl.eq.1) GROUP='D5h'
        If(NNEI.eq.7.and.ITpl.eq.2) GROUP='C3v'
        If(NNEI.eq.8.and.ITpl.eq.1) GROUP='D4d'
        If(NNEI.eq.8.and.ITpl.eq.2) GROUP='D2d'
        If(NNEI.eq.9.and.ITpl.eq.1) GROUP='D3h'
        If(NNEI.eq.9.and.ITpl.eq.2) GROUP='C4v'
        If(NNEI.eq.10.and.ITpl.eq.1) GROUP='D4d'
        If(NNEI.eq.10.and.ITpl.eq.2) GROUP='D2d'
        If(NNEI.eq.11.and.ITpl.eq.1) GROUP='C5v'
        If(NNEI.eq.11.and.ITpl.eq.2) GROUP='C2v'
        If(NNEI.eq.12.and.ITpl.eq.1) GROUP='Ih'
        If(NNEI.eq.12.and.ITpl.eq.2) GROUP='Oh'
        If(NNEI.eq.12.and.ITpl.eq.3) GROUP='D6h'
        If(NNEI.eq.12.and.ITpl.eq.4) GROUP='D3h'
        If(NNEI.eq.13.and.ITpl.eq.1) GROUP='C3v'
        If(NNEI.eq.14.and.ITpl.eq.1) GROUP='D6d'
        If(Score.gt.6.0D-2) CONF='MEDIUM'
       EndIf
      ElseIf(MaxC.ge.3) then
       GROUP='C3v'
       CONF='MEDIUM'
      ElseIf(MaxC.eq.2) then
       GROUP='Cs'
       CONF='MEDIUM'
      EndIf
      Return
      End
