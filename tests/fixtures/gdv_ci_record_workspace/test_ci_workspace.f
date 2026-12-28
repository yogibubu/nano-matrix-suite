      Program TstNRC
      Implicit Real*8(A-H,O-Z)
      Common/TstFil/IDat(22000),NFile,KPos
      Dimension NList(3)
      Data NList/0,99,10198/
      Do 30 J=1,3
        Do 10 I=1,22000
          IDat(I)=0
   10   Continue
        NCount=NList(J)
        IDat(4)=5292
        IDat(5)=9
        IDat(6)=65537
        IDat(8)=NCount
        NFile=11+2*NCount
        KPos=0
        Call MCMNRC(1,NRec)
        If(NRec.ne.Max(10000,NCount)) Stop 1
        If(KPos.ne.5) Stop 2
   30 Continue
      Write(*,*) 'PASS: record bounds and stream position.'
      End
      Integer Function ITqry(IFile)
      Implicit Real*8(A-H,O-Z)
      Common/TstFil/IDat(22000),NFile,KPos
      ITqry=NFile
      Return
      End
      Integer Function IntOWP(N)
      Implicit Real*8(A-H,O-Z)
      IntOWP=N
      Return
      End
      Subroutine FileIO(IOp,IFile,N,IBuf,IStart)
      Implicit Real*8(A-H,O-Z)
      Common/TstFil/IDat(22000),NFile,KPos
      Dimension IBuf(*)
      If(IFile.lt.0) KPos=IStart
      Do 10 I=1,N
        IBuf(I)=IDat(KPos+I)
   10 Continue
      KPos=KPos+N
      Return
      End
      Subroutine GTMEIJ(IFile,NSec,NOrb,NWT,MXNWT)
      Implicit Real*8(A-H,O-Z)
      Common/TstFil/IDat(22000),NFile,KPos
      NSec=IDat(4)
      NOrb=IDat(5)
      NWT=41
      MXNWT=5292
      KPos=5
      Return
      End
      Subroutine GauErr(Text)
      Character*(*) Text
      Write(*,*) Text
      Stop 3
      End
