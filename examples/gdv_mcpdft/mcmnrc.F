*Deck MCMNRC
      Subroutine MCMNRC(IFile,NRec)
      Implicit Real*8(A-H,O-Z)
C
C     Size symbolic CI work arrays from the stored records.  A fixed
C     bound of 10000 is insufficient for some complete active spaces.
C     Read only record headers; leave the stream at the first record.
C
      NRec=10000
      NFile=ITqry(IFile)
      If(NFile.lt.5) Return
      Call GTMEIJ(IFile,NSec,NOrb,NWT,MXNWT)
      If(NSec.le.0.or.NOrb.le.0) Return
      IPos=5
   10 If(IPos+3.gt.NFile)
     $  Call GauErr('MCMNRC incomplete symbolic record header.')
      Call FileIO(2,-IFile,1,IHead,IPos)
      Call FileIO(2,-IFile,1,NCount,IPos+2)
      If(NCount.lt.0)
     $  Call GauErr('MCMNRC negative symbolic record size.')
      NJump=3+IntOWP(NCount)+NCount
      If(NJump.gt.NFile-IPos)
     $  Call GauErr('MCMNRC truncated symbolic record.')
      NRec=Max(NRec,NCount)
      IPos=IPos+NJump
      If(IHead.ne.0) Goto 10
      Call GTMEIJ(IFile,NSec,NOrb,NWT,MXNWT)
      Return
      End
