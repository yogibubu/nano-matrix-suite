      Program MCMChk
      Implicit Real*8(A-H,O-Z)
C     Value-only test harness; compiled and run on the compute host.
      Read(5,*) N
      Do 10 I=1,N
        Read(5,*) RA,RB,GA,GB,GC
        Call MCMXC(RA,RB,GA,GB,GC,EX,EC,CS)
        Write(6,1000) EX,EC,CS
 1000   Format(1P,3D26.17)
   10 Continue
      End
