*Deck MCMExp
      Subroutine MCMExp(IFlag,IState,NState,NSec,NOrb,NEA,NEB,
     $  NStr,C,Energy,V,NW)
      Implicit Real*8(A-H,O-Z)
C
C     Export individual real singlet CAS states in the common MO basis.
C     Only the native Hartree-Waller singlet representation is accepted.
C     Workspace follows the Gaussian GetSCM/IntOWP convention.
C
      Parameter (MaxIOp=DEFMAXIOP)
      Common/IOp/IOp(MaxIOp)
      Common/SCMMCS/IP(3000),N,NBMX,NCore,NVal,NVirt,IMax,ITN,
     $  NLilG,NBigG,NOOC,NFC,IStrt,NEndFG
      Common/IRWMCS/IRwY,IRwY0,IRwMC(18)
      Common/Fi2800/IF2222,IF2433,IF2800,IMyInt,IF2113
      Common/MCNTT/NPlus2,NSq
      Common/SCMMC1/ALDMP(4),BTSHT(3),FACUV,DOV,DOOVV,SCMX,
     $  DSCALE,WEIT(20)
      Common/IO/In,IOut,IPunch
      Dimension C(NSec),V(NW)
      Character*40 FName
      If(IOp(299).eq.0.or.NEndFG.ne.1) Return
      If(IOp(299).ne.1.or.Mod(IFlag,10).ne.1.or.NEA.ne.NEB)
     $  Call GauErr('MCMExp requires real Hartree-Waller singlet CAS.')
      If(NOrb.gt.30.or.NState.gt.20.or.NStr*(NStr+1)/2.ne.NSec)
     $  Call GauErr('MCMExp unsupported CAS dimensions.')
      NPair=NOrb*(NOrb+1)/2
      NG=NPair*(NPair+1)/2
      ILst=NSec+1
      IIIZ=ILst+IntOWP(NStr)
      IIE=IIIZ+IntOWP(NEA*NOrb)
      IMap=IIE+IntOWP(NEA)
      ISign=IMap+IntOWP(NOrb*NOrb*NStr)
      IC=ISign+IntOWP(NOrb*NOrb*NStr)
      IDM=IC+NStr*NStr
      IAB=IDM+NOrb*NOrb
      IMO=IAB+NOrb**4
      IG=IMO+N*N
      ICV=IG+NG
      IV=ICV+NSec
      Call GetSCM(IV,V,NGot,'MCMExp',0)
      Call AMove(NSec,C,V(ICV))
      Call BldIIZ(NEA,NOrb,V(IIIZ))
      Call GenLis(NEA,NOrb,NStr,V(ILst),V(IIE),V(IIIZ))
      Call MCMRDM(NOrb,NEA,NStr,NSec,V(ILst),V(IIIZ),V(ICV),
     $  V(IMap),V(ISign),V(IC),
     $  V(IDM),V(IAB),Descr,S2)
      If(Abs(S2).gt.1.0d-7)
     $  Call GauErr('MCMExp reference is not a pure singlet.')
      Call XRead(IRwY,V(IMO),N,N,N,N,0)
      Call FileIO(2,-IMyInt,NG,V(IG),NPlus2)
      Call MCMKos(NOrb,V(IDM),V(IAB),V(IG),Eos)
      Weight=WEIT(IState)
      If(NState.eq.1) Weight=1.0d0
      If(Weight.le.0.0d0)
     $  Call GauErr('MCMExp requires positive state-average weights.')
      Write(FName,1000) IState
 1000 Format('matrix_mc_state_',I3.3,'.dat')
      Open(Unit=91,File=FName,Status='Unknown',Form='Formatted')
      Rewind 91
      Write(91,1010) N,NCore,NOrb,NState,IState,NEA,NStr
 1010 Format(7I12)
      Write(91,1020) Energy,Descr,Eos,Weight,S2
 1020 Format(1P,5D26.17)
      Write(91,1030) (V(IMO+I-1),I=1,N*N)
      Write(91,1030) (V(IDM+I-1),I=1,NOrb*NOrb)
      Write(91,1030) (V(IAB+I-1),I=1,NOrb**4)
      Write(91,1030) (V(IG+I-1),I=1,NG)
      Write(91,1030) (V(IC+I-1),I=1,NStr*NStr)
 1030 Format(1P,3D26.17)
      Call MCLst(NStr,V(ILst))
      EndFile 91
      Close(91)
      Write(IOut,1040) IState,Energy,Descr,Eos,S2
 1040 Format(' MATRIX CAS state ',I3,' E=',F22.13,' D=',F16.12,
     $  ' Kos=',F18.12,' S2=',F14.10)
      Return
      End
*Deck MCMRDM
      Subroutine MCMRDM(M,NE,NS,NC,Lst,IIZ,C,Map,ISgn,CF,DM,
     $  AB,D,S2)
      Implicit Real*8(A-H,O-Z)
      Common/IO/In,IOut,IPunch
      Dimension Map(M,M,NS),ISgn(M,M,NS)
      Dimension Lst(NS),IIZ(NE,M),C(NC),CF(NS,NS),DM(M,M),
     $  AB(M,M,M,M)
C
C     Reuse native string ordering and aiaj fermionic signs.  The
C     off-diagonal Hartree-Waller amplitudes carry 1/sqrt(2).
C
      Call AClear(NS*NS,CF)
      Do 20 I=1,NS
        Do 10 J=1,I
          IJ=I*(I-1)/2+J
          T=C(IJ)
          If(I.ne.J) T=T/Sqrt(2.0d0)
          CF(I,J)=T
          CF(J,I)=T
   10     Continue
   20   Continue
      VNorm=SProd(NS*NS,CF,CF)
      If(Abs(VNorm-1.0d0).gt.1.0d-8) then
        Write(IOut,*) 'MCMRDM dimensions/norm:',M,NE,NS,NC,VNorm
        Call GauErr('MCMRDM unnormalized CI vector.')
      EndIf
C     Cache each one-body string action once. Reusing these integer
C     maps removes repeated fermionic signs and string-index searches
C     from the four-index density loop without altering its summation.
      Call IClear(M*M*NS,Map)
      Call IClear(M*M*NS,ISgn)
      Do 15 IA0=1,NS
        Do 14 IP=1,M
          Do 13 IQ=1,M
            Call aiaj(IP,IQ,Lst(IA0),IBitA,ISignA,0)
            If(ISignA.ne.0) then
              Map(IP,IQ,IA0)=IBi2In(NE,M,IBitA,IIZ)
              ISgn(IP,IQ,IA0)=ISignA
            EndIf
   13       Continue
   14     Continue
   15   Continue
      Call AClear(M*M,DM)
      Call AClear(M**4,AB)
      Do 80 IA0=1,NS
        Do 70 IB0=1,NS
          Do 60 IP=1,M
            Do 50 IQ=1,M
              ISignA=ISgn(IP,IQ,IA0)
              If(ISignA.eq.0) Goto 50
              IA=Map(IP,IQ,IA0)
              DM(IP,IQ)=DM(IP,IQ)+ISignA*CF(IA,IB0)*CF(IA0,IB0)
              Do 40 IR=1,M
                Do 30 IS=1,M
                  ISignB=ISgn(IR,IS,IB0)
                  If(ISignB.eq.0) Goto 30
                  IB=Map(IR,IS,IB0)
                  AB(IP,IQ,IR,IS)=AB(IP,IQ,IR,IS)+
     $              ISignA*ISignB*CF(IA,IB)*CF(IA0,IB0)
   30             Continue
   40           Continue
   50         Continue
   60       Continue
   70     Continue
   80   Continue
      D=0.0d0
      S2=NE
      Trace=0.0d0
      Do 100 IP=1,M
        Trace=Trace+DM(IP,IP)
        D=D+DM(IP,IP)
        Do 90 IQ=1,M
          D=D-DM(IP,IQ)*DM(IQ,IP)
          S2=S2-AB(IP,IQ,IQ,IP)
   90     Continue
  100   Continue
      If(Abs(Trace-NE).gt.1.0d-8)
     $  Call GauErr('MCMRDM wrong particle number.')
      Return
      End
*Deck MCMKos
      Subroutine MCMKos(M,DM,AB,G,Eos)
      Implicit Real*8(A-H,O-Z)
      Dimension DM(M,M),AB(M,M,M,M),G(*)
      Eos=0.0d0
      Do 40 IP=1,M
        Do 30 IQ=1,M
          IJ=Max(IP,IQ)*(Max(IP,IQ)-1)/2+Min(IP,IQ)
          Do 20 IR=1,M
            Do 10 IS=1,M
              KL=Max(IR,IS)*(Max(IR,IS)-1)/2+Min(IR,IS)
              IJKL=Max(IJ,KL)*(Max(IJ,KL)-1)/2+Min(IJ,KL)
              Eos=Eos+G(IJKL)*(AB(IP,IQ,IR,IS)-DM(IP,IQ)*DM(IR,IS))
   10         Continue
   20       Continue
   30     Continue
   40   Continue
      Return
      End
*Deck MCLst
      Subroutine MCLst(N,Lst)
      Implicit Real*8(A-H,O-Z)
      Dimension Lst(N)
      Write(91,1000) (Lst(I),I=1,N)
 1000 Format(6I18)
      Return
      End
*Deck MCMDav
      Subroutine MCMDav(IFlag,NSt,NSec,M,NEA,NEB,NS,IBuVec,
     $  IBuNC,V,NW)
      Implicit Real*8(A-H,O-Z)
      Parameter (MaxIOp=DEFMAXIOP)
      Common/IOp/IOp(MaxIOp)
      Dimension V(NW)
C
C     Collect the completed roots only after Davidson has finished using
C     its work arrays. Read CI vectors and energies from their native
C     archives; never replace the CASSCF energy or response data.
C
      If(IOp(299).eq.0) Return
      Do 10 I=1,NSt
        Call BURead(IBuVec,V,NSec,I)
        Call FileIO(2,-IBuNC,1,Energy,NSec+I-1)
        Call MCMExp(IFlag,I,NSt,NSec,M,NEA,NEB,NS,V,Energy,V,NW)
   10   Continue
      Return
      End
