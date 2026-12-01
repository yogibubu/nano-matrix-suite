subroutine upstream(lmax1,khigh1,f4,r1,q2,acc1,lmax0,khigh0,f0,acc0, &
                            nsplmx,nspl1x,natneq,iord,lmax2,npph,ibl0,iblr,iq,lmaxx,iph,vvalks)
implicit none
integer lmax1,khigh1,lmax0,khigh0,nsplmx,nspl1x,natneq,iord,lmax2,npph,ibl0,iblr,iq,lmaxx,iph
integer i1,l1,m1,k1,i0,l0,m0,k0
real*8 f4(*),r1,q2(-lmax2:lmax2,npph),f0(*),vvalks
real*8 acc1(0:lmaxx,-lmaxx:lmaxx,nspl1x,natneq),acc0(0:lmax0,-lmax0:lmax0,nsplmx)
