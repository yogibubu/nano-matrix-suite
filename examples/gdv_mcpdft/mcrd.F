*Deck MCMNSt
      Subroutine MCMNSt(NSt)
      Implicit Real*8(A-H,O-Z)
      Open(Unit=91,File='matrix_mc_state_001.dat',Status='Old',
     $  Form='Formatted',IOStat=IOS)
      If(IOS.ne.0) Call GauErr('Missing native MC state densities.')
      Read(91,*) N,NC,NA,NSt,IS,NE,NS
      Close(91)
      If(NSt.lt.1.or.NSt.gt.20)
     $  Call GauErr('Invalid number of native MC states.')
      Return
      End
*Deck MCRd
      Subroutine MCRd(ISt,N,NC,NA,CMO,PA,PB,G,Energy,Descr,
     $  Eos,V,NW)
      Implicit Real*8(A-H,O-Z)
      Dimension CMO(N,N),PA(*),PB(*),G(*),V(NW)
      Character*40 FName
C
C     Read one state and obtain the common descriptor from the same
C     normalized state ensemble. No state-specific mixing coefficients.
C
      Call MCMNSt(NSt)
      Descr=0.0d0
      SumW=0.0d0
      Do 10 I=1,NSt
        Write(FName,1000) I
 1000   Format('matrix_mc_state_',I3.3,'.dat')
        Open(Unit=91,File=FName,Status='Old',Form='Formatted',
     $    IOStat=IOS)
        If(IOS.ne.0) Call GauErr('Incomplete native MC state set.')
        Read(91,*) NN,NCC,NAA,NSS,ISS,NE,NS
        If(NN.ne.N.or.NCC.ne.NC.or.NAA.ne.NA.or.NSS.ne.NSt.or.
     $    ISS.ne.I) Call GauErr('Inconsistent native MC states.')
        Read(91,*) E,D,RK,W,S2
        Close(91)
        If(W.le.0.0d0.or.Abs(S2).gt.1.0d-7)
     $    Call GauErr('Invalid MC ensemble weight or spin.')
        Descr=Descr+W*D
        SumW=SumW+W
   10   Continue
      If(Abs(SumW-1.0d0).gt.1.0d-8)
     $  Call GauErr('Native MC ensemble weights not normalized.')
      IMO=1
      IDM=IMO+N*N
      IAB=IDM+NA*NA
      IV=IAB+NA**4
      Call TstCor(IV,NW,'MCRd')
      Write(FName,1000) ISt
      Open(Unit=91,File=FName,Status='Old',Form='Formatted')
      Read(91,*) NN,NCC,NAA,NSS,ISS,NE,NS
      Read(91,*) Energy,D,Eos,W,S2
      Read(91,*) (V(IMO+I-1),I=1,N*N)
      Read(91,*) (V(IDM+I-1),I=1,NA*NA)
      Read(91,*) (V(IAB+I-1),I=1,NA**4)
      Close(91)
      Do 30 I=1,N
        Do 20 J=1,N
   20     CMO(I,J)=V(IMO+(I-1)*N+J-1)
   30   Continue
      Call MCMPAO(N,NC,NA,CMO,V(IDM),PA,PB)
      Call MCMPi(NA,V(IAB),G)
      Return
      End
*Deck MCMPAO
      Subroutine MCMPAO(N,NC,NA,CMO,DM,PA,PB)
      Implicit Real*8(A-H,O-Z)
      Dimension CMO(N,N),DM(NA,NA),PA(*),PB(*)
      IJ=0
      Do 50 I=1,N
        Do 40 J=1,I
          IJ=IJ+1
          Core=0.0d0
          Act=0.0d0
          Do 10 K=1,NC
   10       Core=Core+CMO(I,K)*CMO(J,K)
          Do 30 K=1,NA
            Do 20 L=1,NA
   20         Act=Act+CMO(I,NC+K)*DM(K,L)*CMO(J,NC+L)
   30       Continue
          PA(IJ)=Core+Act
          PB(IJ)=Act
   40     Continue
   50   Continue
      Return
      End
*Deck MCMPi
      Subroutine MCMPi(M,AB,G)
      Implicit Real*8(A-H,O-Z)
      Dimension AB(M,M,M,M),G(*)
C     Sum ordered alpha-beta elements into the packed pair polynomial.
C     The explicit multiplicities replace Raf4D in this density path.
      MT=M*(M+1)/2
      Call AClear(MT*(MT+1)/2,G)
      Do 40 IP=1,M
        Do 30 IQ=1,M
          IJ=Max(IP,IQ)*(Max(IP,IQ)-1)/2+Min(IP,IQ)
          Do 20 IR=1,M
            Do 10 IS=1,M
              KL=Max(IR,IS)*(Max(IR,IS)-1)/2+Min(IR,IS)
              IJKL=Max(IJ,KL)*(Max(IJ,KL)-1)/2+Min(IJ,KL)
              G(IJKL)=G(IJKL)+AB(IP,IQ,IR,IS)
   10         Continue
   20       Continue
   30     Continue
   40   Continue
      Return
      End
*Deck MCMXC
      Subroutine MCMXC(RA,RB,GA,GB,GC,X,C,CS)
      Implicit Real*8(A-H,O-Z)
C
C     Value-only PBE components for translated densities.  Correlation
C     uses the native Gaussian PW91Lc/PBEH0 kernels. Stoll separation
C     is C_parallel=C[RA,0]+C[0,RB], C_antiparallel=C-C_parallel.
C
      X=XMPBE(RA,GA)+XMPBE(RB,GB)
      Call MCMC(RA,RB,GA+GB+2.0d0*GC,C)
      Call MCMC(RA,0.0d0,GA,CA)
      Call MCMC(0.0d0,RB,GB,CB)
      CS=CA+CB
      Return
      End
*Deck XMPBE
      Function XMPBE(Rho,Gam)
      Implicit Real*8(A-H,O-Z)
      Parameter (XMu=0.2195149727645171d0,Cappa=0.804d0)
      XMPBE=0.0d0
      If(Rho.le.1.0d-15) Return
      Pi=4.0d0*ATan(1.0d0)
      S2=Max(0.0d0,Gam)/(4.0d0*(6.0d0*Pi*Pi)**(2.0d0/3.0d0)*
     $  Rho**(8.0d0/3.0d0))
      Fx=1.0d0+Cappa-Cappa/(1.0d0+XMu*S2/Cappa)
      XMPBE=-0.75d0*(6.0d0/Pi)**(1.0d0/3.0d0)*
     $  Rho**(4.0d0/3.0d0)*Fx
      Return
      End
*Deck MCMC
      Subroutine MCMC(RA,RB,Gam,C)
      Implicit Real*8(A-H,O-Z)
      Dimension E(21),H(35)
      Logical Init
      C=0.0d0
      Rho=RA+RB
      If(Rho.le.1.0d-15) Return
      Pi=4.0d0*ATan(1.0d0)
      S=(3.0d0/(4.0d0*Pi*Rho))**(1.0d0/3.0d0)
      XSmall=1.0d-20
      Call AClear(21,E)
      Call AClear(35,H)
C     IGoodP=1 uses the PBE spin-interpolation convention of LibXC:
C     the published correlation parameter and exact spin factors.
      Call PW91Lc(0,1,XSmall,S,RA,RB,Z,E(1),E(2),E(3),E(4),
     $  E(5),E(6),E(7),E(8),E(9),E(10),E(11),E(12),E(13),E(14),
     $  E(15),E(16),E(17),E(18),E(19),E(20),E(21))
      Init=.True.
C     PBEH0 uses beta=15.75592*0.004235. Rescale its gradient to
C     evaluate the standard beta exactly, without changing that kernel.
      GRho=Sqrt(Max(0.0d0,Gam)*0.06672455060314922d0/
     $  (15.75592d0*0.004235d0))
      Call PBEH0(1,0,Init,XSmall,RA,RB,GRho,S,Z,E(1),E(2),E(3),
     $  E(4),E(5),E(6),E(7),E(8),E(9),E(10),E(11),E(12),E(13),
     $  E(14),E(15),H(1),H(2),H(3),H(4),H(5),H(6),H(7),H(8),
     $  H(9),H(10),H(11),H(12),H(13),H(14),H(15),H(16),H(17),
     $  H(18),H(19),H(20),H(21),H(22),H(23),H(24),H(25),H(26),
     $  H(27),H(28),H(29),H(30),H(31),H(32),H(33),H(34),H(35))
      C=Rho*(E(1)+H(1))
      Return
      End
